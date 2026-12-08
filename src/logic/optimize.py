from z3 import Optimize, Solver, sat, unsat, is_true, is_false, is_int_value, is_rational_value, RealVal, ToReal, is_const, Z3_OP_UNINTERPRETED

def _to_python(value):
    if is_true(value):
        return True
    if is_false(value):
        return False
    if is_int_value(value):
        return value.as_long()
    if is_rational_value(value):
        return value.numerator_as_long() / value.denominator_as_long()
    return str(value)


def optimize_variable(sample, target, variables, domains, categorical_constraints,
                      relational_constraints, class_0, maximize=True, timeout_ms=10000):

    if target not in variables:
        raise ValueError(f"Variável inexistente: {target}")

    fixed = {f: v for f, v in sample.items() if f != target}

    missing = [n for n in variables if n not in fixed and n != target]
    if missing:
        return {'status': 'incomplete_input', 'value': None, 'missing': missing}

    invalid = set(fixed) - set(variables)
    if invalid:
        raise ValueError(f"Features inexistentes: {invalid}")

    opt = Optimize()
    opt.set("timeout", timeout_ms)
    opt.add(*domains, *categorical_constraints, *relational_constraints)
    opt.add(*[variables[f] == v for f, v in fixed.items()])

    if opt.check() != sat:
        return {'status': 'invalid_input', 'value': None}

    opt.add(class_0)
    handle = opt.maximize(variables[target]) if maximize else opt.minimize(variables[target])

    result = opt.check()

    if result == unsat:
        return {'status': 'no_approval_possible', 'value': None}
    if result != sat:
        return {'status': 'unknown', 'value': None}

    bound = handle.upper() if maximize else handle.lower()
    model = opt.model()

    if str(bound) in ('oo', '+oo', '-oo', 'oo*(1)') or 'oo' in str(bound):
        return {'status': 'unbounded', 'value': None}

    return {
        'status': 'ok',
        'value': _to_python(model.eval(variables[target], model_completion=True)),
    }

LOAN_MIN = 500
LOAN_MAX = 35000


def _features_used(expr):
    if is_const(expr) and expr.decl().kind() == Z3_OP_UNINTERPRETED:
        return {expr.decl().name()}
    names = set()
    for child in expr.children():
        names |= _features_used(child)
    return names


def max_loan_amount(sample, variables, domains, categorical_constraints,
                    class_0, class_1, timeout_ms=10000):

    fixed = {f: v for f, v in sample.items()
             if f not in ('loan_amnt', 'loan_percent_income')}

    needed = _features_used(class_0) | _features_used(class_1) | {'person_income'}
    needed -= {'loan_amnt', 'loan_percent_income'}
    missing = sorted(needed - set(fixed))
    if missing:
        return {'status': 'incomplete_input', 'missing': missing}

    amount = variables['loan_amnt']

    base = list(domains) + list(categorical_constraints)
    base += [variables[f] == v for f, v in fixed.items()]
    base.append(ToReal(amount) ==
                variables['loan_percent_income'] * RealVal(str(fixed['person_income'])))
    base += [amount >= LOAN_MIN, amount <= LOAN_MAX]

    solver = Solver()
    solver.add(*base)
    if solver.check() != sat:
        return {'status': 'invalid_input'}

    opt = Optimize()
    opt.set("timeout", timeout_ms)
    opt.add(*base)
    opt.add(class_0)
    opt.maximize(amount)
    result = opt.check()

    if result == unsat:
        return {'status': 'no_approval_possible'}
    if result != sat:
        return {'status': 'unknown'}

    value = opt.model().eval(amount, model_completion=True).as_long()

    solver.add(amount < value, class_1)
    return {
        'status': 'ok',
        'value': value,
        'dataset_limit': value == LOAN_MAX,
        'has_rejected_below': solver.check() == sat,
    }