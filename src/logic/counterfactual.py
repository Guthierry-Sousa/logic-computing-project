from z3 import *

IMMUTABLE_DEFAULT = ()  

def create_counterfactual(sample, ctx, immutable=IMMUTABLE_DEFAULT):
    variables = ctx["variables"]
    scales = ctx.get("scales", {})

    opt = Optimize()
    opt.set("timeout", 300000)

    cf = {f: Const(f + "_cf", v.sort()) for f, v in variables.items()}
    subs = [(variables[f], cf[f]) for f in variables]

    for key in ("domains", "categorical_constraints", "relational_constraints"):
        for expr in ctx[key]:
            opt.add(substitute(expr, *subs))
    opt.add(substitute(ctx["class_0"], *subs))

    for f in immutable:
        if f in sample:
            opt.add(cf[f] == sample[f])

    distances = []
    for f, original in sample.items():
        var = cf[f]
        if is_bool(var):
            distances.append(If(var != bool(original), 1, 0))
        elif f in scales:
            diff = var - original
            distances.append(If(diff >= 0, diff, -diff) / scales[f])
        else:
            distances.append(If(var != original, 1, 0))
    opt.minimize(Sum(distances))

    result = opt.check()
    if result == unknown:
        return None   
    if result != sat:
        return None

    model = opt.model()
    changes = {}
    for f, original in sample.items():
        value = _to_python(model.eval(cf[f], model_completion=True))
        if value != original:
            changes[f] = {"original": original, "new": value}
    return changes


def _to_python(v):
    if is_true(v):
        return True
    if is_false(v):
        return False
    if is_int_value(v):
        return v.as_long()
    if is_rational_value(v):
        return round(v.numerator_as_long() / v.denominator_as_long(), 4)
    return str(v)





