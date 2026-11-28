"""Format the study results as LaTeX tables for the PLOS layout."""
from __future__ import annotations
import math

FAMILIES = {"solomon": 56, "homberger": 60, "cvrplib": 50}
PIPELINES = ("native", "shared")
CERA = "CERA_full_reimplementation"
DRL = "DRL_LS_adaptation"
METHODS = ("OR_Tools_corridor_adaptation", "ACO_corridor_adaptation", "nearest_feasible", "random_feasible",
           "AM_MARL_adaptation", "heterogeneous_fleet_attention_adaptation", DRL, CERA)
EXT_METHODS = (CERA, DRL, "OR_Tools_corridor_adaptation", "ACO_corridor_adaptation")
VARIANTS = ("cera_full", "no_edge_bias", "no_feasibility_projection", "no_workload", "no_curriculum", "no_repair")
COMPONENTS = ("distance", "energy", "delay", "risk", "station_cv")
BASE = (1., .55, .8, .45, .3)
PREFS = ("base",) + tuple(f"{c}_x{m}" for c in COMPONENTS for m in ("0p5", "2p0"))
DISPLAY = {"solomon": "Solomon-UAV", "homberger": "Homberger-UAV", "cvrplib": "CVRPLIB-UAV",
           "OR_Tools_corridor_adaptation": "OR-Tools adaptation", "ACO_corridor_adaptation": "ACO adaptation",
           "nearest_feasible": "Nearest feasible", "random_feasible": "Random feasible",
           "AM_MARL_adaptation": "AM adaptation", "heterogeneous_fleet_attention_adaptation": "HCV attention adaptation",
           DRL: "DRL+LS adaptation", CERA: "CERA-MAPPO", "cera_full": "Full CERA-MAPPO",
           "no_edge_bias": "Without edge bias", "no_feasibility_projection": "Without hard projection",
           "no_workload": "Without workload term", "no_curriculum": "Without curriculum", "no_repair": "Without native repair"}
MISSING = r"\textemdash{}"


def require(value, message):
    if not value:
        raise ValueError("result table projection: " + message)


def number(value, nullable=False):
    if value is None or value == "":
        require(nullable, "required value is missing")
        return None
    require(type(value) in (int, float, str), "boolean or foreign numeric type")
    try:
        result = float(value)
    except (TypeError, ValueError):
        raise ValueError("result table projection: invalid numeric text") from None
    require(math.isfinite(result), "non-finite value")
    return result


def fmt(value, digits=2, scale=1., nullable=False):
    result = number(value, nullable)
    return MISSING if result is None else f"{result * scale:.{digits}f}"


def mean_sd(row, metric, digits=2):
    mean = number(row[metric + "_mean"])
    sd = number(row[metric + "_sd_between_cases"])
    require(sd >= 0., "negative sample SD")
    return f"${mean:.{digits}f} \\pm {sd:.{digits}f}$"


def percent(value):
    result = number(value)
    require(0. <= result <= 1., "fraction is outside [0,1]")
    return fmt(result, 1, 100.)


def tex(value):
    replacements = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$",
                    "#": r"\#", "_": r"\_", "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}
    return "".join(replacements.get(c, c) for c in str(value))


def groups(pipelines=PIPELINES):
    return {(experiment, family, pipeline, method)
            for experiment, families, methods in (("controls", FAMILIES, METHODS), ("ablations", ("solomon",), VARIANTS))
            for family in families for pipeline in pipelines for method in methods}


def index_rows(rows, fields, expected):
    result = {}
    for row in rows:
        key = tuple(row[name] for name in fields)
        require(key not in result, "duplicate result group")
        result[key] = row
    require(set(result) == set(expected), "missing or unexpected exact result group")
    return result


def validate(summary, paired, extension, raw_summary, seed_summary):
    fields = ("experiment", "family", "pipeline", "method")
    main = index_rows(summary, fields, groups())
    raw = index_rows(raw_summary, fields, groups(("raw",)))
    seed = index_rows(seed_summary, fields, groups())
    for key, row in list(main.items()) + list(raw.items()):
        require(number(row["operating_instances"]) == FAMILIES[key[1]] and number(row["seeds_per_instance"]) == 5,
                "complete case/seed denominator differs")
        mean_sd(row, "cost")
        percent(row["served_fraction_mean"])
        percent(row["instance_feasible_rate_mean"])
    for key, row in seed.items():
        require(number(row["test_instances"]) == FAMILIES[key[1]] and number(row["protocol_seeds"]) == 5
                and number(row["seed_sd_ddof"]) == 1, "seed variability denominator differs")
    pair_keys = {(e, f, p, m) for e, f, p, m in groups() if m != (CERA if e == "controls" else "cera_full")}
    pairs = index_rows(paired, ("experiment", "family", "pipeline", "comparator"), pair_keys)
    for key, row in pairs.items():
        require(row["pair_unit"] == "five_seed_mean_per_operating_instance" and number(row["n_pairs"]) == FAMILIES[key[1]], "paired unit differs")
        require(number(row["holm_family_size"]) == (7 if key[0] == "controls" else 5), "Holm family differs")
        require(row["cera_method"] == (CERA if key[0] == "controls" else "cera_full"), "paired reference differs")
        low, mean, high = (number(row[name]) for name in ("t95_ci_low", "mean_paired_cost_difference", "t95_ci_high"))
        require(low <= mean <= high and 0. <= number(row["wilcoxon_p_holm"]) <= 1., "CI/p semantics differ")
    ext_keys = {("sensitivity", family, preference, None, method, pipeline)
                for family in FAMILIES for preference in PREFS for method in EXT_METHODS for pipeline in PIPELINES}
    ext_keys |= {("scalability", "homberger", "base", size, method, pipeline)
                 for size in (800, 1000) for method in EXT_METHODS for pipeline in PIPELINES}
    ext = {}
    for row in extension:
        size = row["scale_customers"]
        if size is None or size == "":
            size = None
        else:
            value = number(size)
            require(value == int(value), "fractional stress customer count")
            size = int(value)
        require(size in (None, 800, 1000), "unexpected stress size")
        key = (row["phase"], row["family"], row["preference"], size, row["method"], row["pipeline"])
        require(key not in ext, "duplicate preference/stress group")
        require(number(row["operating_instances"]) == 6 and number(row["seeds_per_instance"]) == 5
                and number(row["evaluated_seed_records"]) == 30 and number(row["execution_error_records"]) == 0,
                "extension denominators differ")
        ext[key] = row
    require(set(ext) == ext_keys, "complete264 preference plus16 stress groups required")
    return main, pairs, ext, raw, seed


def tabular(caption, label, headers, rows, *, long=False, note="", simulation=False):
    prefix = "SIMULATED LAYOUT CHECK. " if simulation else ""
    cols = "l" + "r" * (len(headers)-1)
    lines = ["% Pure presentation. Real use requires accepted source exports; this is not an acceptance receipt."]
    if not long:
        lines += [r"\begin{table}[!htbp]"]
    lines += [r"\begingroup\fontsize{8}{"+("9" if long else "10")+r"}\selectfont\setlength{\tabcolsep}{"+("1.5pt" if long else "3pt")+"}",
              r"\begin{adjustwidth}{-2.25in}{0in}\centering"]
    if long:
        lines += [r"\begin{longtable}{"+cols+"}", r"\caption{"+tex(prefix+caption)+r"}\label{"+label+r"}\\", r"\toprule"]
    else:
        lines += [r"\caption{"+tex(prefix+caption)+r"}\label{"+label+"}", r"\begin{tabular}{"+cols+"}", r"\toprule"]
    lines += [" & ".join(headers)+r" \\", r"\midrule"]
    if long:
        lines += [r"\endfirsthead", r"\toprule", " & ".join(headers)+r" \\", r"\midrule", r"\endhead"]
    for row in rows:
        require(len(row) == len(headers), "table column mismatch")
        lines.append(" & ".join(row)+r" \\")
    lines += [r"\bottomrule", r"\end{longtable}" if long else r"\end{tabular}"]
    if note:
        lines += [r"\par\smallskip{\footnotesize\raggedright "+tex(prefix+note)+r"\par}"]
    lines += [r"\end{adjustwidth}", r"\endgroup"]
    if not long:
        lines += [r"\end{table}"]
    return "\n".join(lines)+"\n"


def build_tables(summary, paired, extension, raw_summary, seed_summary, *, simulation=False):
    """No inference or recalculation: formatting and explicit unit conversions only."""
    main, pairs, ext, raw, seed = validate(summary, paired, extension, raw_summary, seed_summary)
    outputs = {}
    rows = []
    for family in FAMILIES:
        for method in METHODS:
            r = raw["controls", family, "raw", method]
            n, s = (main["controls", family, p, method] for p in PIPELINES)
            rows.append([tex(DISPLAY[family]), tex(DISPLAY[method]), mean_sd(r,"cost"), mean_sd(n,"cost"), mean_sd(s,"cost"), percent(s["served_fraction_mean"]), percent(s["instance_feasible_rate_mean"])])
    outputs["main_controls.tex"] = tabular("Raw construction, native planning and common shared repair across the three families.", "tab:mainresults",
        ["Family", "Method", "Raw cost", "Native cost", "Shared cost", r"\shortstack{Shared\\served (\%)}", r"\shortstack{Shared complete\\feasible (\%)}"], rows,
        note="Cost entries are family mean plus/minus sample SD of the five-seed case means;56/60/50 operating instances, five seeds each. Raw is descriptive. AM/DRL shared is a controlled duplicate. All complete outcomes and unweighted components are retained in supporting CSV.", simulation=simulation)
    rows = []
    for size in (800,1000):
        for method in EXT_METHODS:
            for pipeline in PIPELINES:
                row = ext["scalability","homberger","base",size,method,pipeline]
                rows.append([str(size),tex(DISPLAY[method]),tex(pipeline),mean_sd(row,"cost"),percent(row["served_fraction_mean"]),percent(row["instance_feasible_rate_mean"]),mean_sd(row,"pipeline_seconds")])
    outputs["stress240.tex"] = tabular("The complete stress experiment with five fixed stations at 800 and 1000 customers.", "tab:scale",
        ["Customers","Method","View","Cost",r"Served (\%)",r"\shortstack{Complete\\feasible (\%)}","Pipeline (s)"],rows,
        note="Six cases per size, five seeds within each case then case mean/sample SD; all 240 records. Pipeline time excludes separately reported preprocessing, checkpoint and graph load. Policies trained on Homberger are used without training or fine-tuning at the stress sizes.",simulation=simulation)
    rows = []
    for variant in VARIANTS:
        r = raw["ablations","solomon","raw",variant]
        n,s = (main["ablations","solomon",p,variant] for p in PIPELINES)
        rows.append([tex(DISPLAY[variant]),mean_sd(r,"cost"),mean_sd(n,"cost"),mean_sd(s,"cost"),percent(s["instance_feasible_rate_mean"]),fmt(s["station_cv_mean"],3)])
    outputs["Solomon_ablation.tex"] = tabular("Five component removals and the complete method on Solomon-UAV.","tab:ablation",
        ["Condition","Raw cost","Native cost","Shared cost",r"\shortstack{Shared complete\\feasible (\%)}",r"\shortstack{Shared\\station CV}"],rows,
        note="All 56 cases, five seeds each, and all six conditions. Cost is mean plus/minus sample case SD. Raw rows are descriptive; the native/shared paired cost comparisons and original Holm adjustments are reported separately. Component conclusions concern Solomon-UAV.",simulation=simulation)
    rows = []
    for key in sorted(pairs):
        row=pairs[key]; value=number(row["wilcoxon_p_holm"])
        p = "$<0.001$" if value < .001 else fmt(value,3)
        interval="["+fmt(row["t95_ci_low"])+", "+fmt(row["t95_ci_high"])+"]"
        rows.append([tex(key[0]),tex(DISPLAY[key[1]]),tex(key[2]),tex(DISPLAY[key[3]]),str(int(number(row["n_pairs"]))),fmt(row["mean_paired_cost_difference"])+" "+interval,fmt(row["ratio_of_mean_costs_percent_reduction"],2,nullable=True),p,fmt(row["effect_d_z"],3,nullable=True)])
    outputs["S_paired52.tex"] = tabular("All 52 predeclared native/shared paired cost comparisons.","tab:supp_paired",
        ["Study","Family","View","Comparator","Cases",r"\shortstack{$\Delta$\\{[pointwise 95\% CI]}}",r"\shortstack{Reduction\\(\%)}",r"Holm $p$",r"$d_z$"],rows,long=True,
        note="Delta is comparator minus CERA or removed-component minus full CERA. Intervals are pointwise 95% t intervals for the mean paired difference. The percentage is ratio of mean costs with the comparator denominator. Wilcoxon p-values have Holm adjustment within 7 comparisons per main family/view and 5 per Solomon ablation view, eight families. Undefined values remain a dash.",simulation=simulation)
    rows=[]
    for family in FAMILIES:
        for preference in PREFS:
            row=ext["sensitivity",family,preference,None,CERA,"shared"]
            rows.append([tex(DISPLAY[family]),tex(preference),fmt(row["distance_km_mean"]),fmt(row["energy_model_units_mean"]),fmt(row["delay_min_mean"]),fmt(row["risk_mean"]),fmt(row["station_cv_mean"],3),percent(row["instance_feasible_rate_mean"])])
    outputs["preferences33.tex"] = tabular("Five unweighted component outcomes for the fixed CERA/shared preference panel.","tab:sensitivity",
        ["Family","Setting",r"\shortstack{Distance\\(km)}",r"\shortstack{Energy\\(model units)}",r"\shortstack{Delay\\(min)}","Risk","Station CV",r"\shortstack{Complete\\feasible (\%)}"],rows,long=True,
        note="All 11 fixed settings on six prospectively selected cases per family. Five seeds are averaged within each case before equal case weighting. Raw initializers remain fixed; weighted repair reruns. These component means describe outcomes in their original units. All 264 groups and dispersion fields remain in the accepted supporting CSV.",simulation=simulation)
    rows=[]
    settings=[("base",BASE)]
    for index, component in enumerate(COMPONENTS):
        for multiplier in (.5,2.):
            weights=list(BASE);weights[index]*=multiplier
            settings.append((f"{component}_x{str(multiplier).replace('.', 'p')}",weights))
    require(tuple(name for name,_ in settings)==PREFS,"preference design identity differs")
    for name, weights in settings:
        rows.append([tex(name),*[fmt(w,3) for w in weights]])
    outputs["preference_weights11.tex"] = tabular("Predeclared objective weights for all 11 preference settings.","tab:risk_weight",
        ["Setting","Distance","Energy","Delay","Risk","Station CV"],rows,
        note="Missing-customer penalty 20 remains fixed. One component at a time is multiplied by 0.5 or 2. The policies and raw routes stay fixed while weighted repair reruns.",simulation=simulation)
    rows=[]
    for family in FAMILIES:
        for pipeline in ("raw",*PIPELINES):
            row=(raw if pipeline=="raw" else main)["controls",family,pipeline,CERA]
            rows.append([tex(DISPLAY[family]),tex(pipeline),percent(row["served_fraction_mean"]),percent(row["instance_feasible_rate_mean"]),fmt(row["missing_mean"],3),fmt(row["duplicates_mean"],3),fmt(row["violation_penalty_mean"],3)])
    outputs["complete_instance_diagnostics.tex"] = tabular("CERA construction and refinement outcomes on complete operating instances.","tab:violation_breakdown",
        ["Family","View",r"Served (\%)",r"\shortstack{Complete\\feasible (\%)}","Missing","Duplicates","Violation penalty"],rows,
        note="Five-seed means within cases, then family means with all cases retained. Served fraction uses the customer denominator; complete feasibility applies to the whole operating instance. Repair preserves the served customer multiset.",simulation=simulation)
    rows=[]
    for key in sorted(seed):
        row=seed[key]
        require(number(row["cost_sample_sd_between_protocol_seed_means"]) >= 0., "negative between-seed SD")
        rows.append([tex(key[0]),tex(DISPLAY[key[1]]),tex(key[2]),tex(DISPLAY[key[3]]),str(FAMILIES[key[1]]),fmt(row["cost_mean_of_seed_case_means"]),fmt(row["cost_sample_sd_between_protocol_seed_means"])])
    outputs["S_seed_variability60.tex"] = tabular("Descriptive cost variability across five protocol seeds.","tab:supp_seed_variability",
        ["Study","Family","View","Method","Cases","Mean cost","Seed-mean SD"],rows,long=True,
        note="For each seed the whole identical family case set is averaged first; the five resulting seed means have sample SD with ddof=1. Between-case SD is reported separately, using the same complete set of cases.",simulation=simulation)
    require(len(outputs)==8,"unexpected table projection inventory")
    return outputs
