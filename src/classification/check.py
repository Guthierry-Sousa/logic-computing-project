from z3 import *

IGNORED_FEATURES = {'loan_status', 'loan_percent_income'}

def check_possible_classes(sample, variables, domains, categorical_constraints, relational_constraints , class_0, class_1):

    invalid_features = set(sample) - set(variables)

    if invalid_features:
        raise ValueError(
            f"Features inexistentes: {invalid_features}"
        )

    solver = Solver()
    solver.add(*domains)
    solver.add(*categorical_constraints)
    solver.add(*relational_constraints)

    for feature, value in sample.items():
        solver.add(variables[feature] == value)

    base_result = solver.check()

    if base_result == unsat:
        return {
            'status': 'invalid_input',
            'message': 'As informações fornecidas são incompatíveis com os domínios.'
        }

    if base_result == unknown:
        return {
            'status': 'unknown',
            'message': solver.reason_unknown()
        }

    solver.push()
    solver.add(class_0)
    result_0 = solver.check()
    solver.pop()

    solver.push()
    solver.add(class_1)
    result_1 = solver.check()
    solver.pop()

    if result_0 == sat and result_1 == unsat:
        status = 'solicitação aprovada (baixo risco de inadimplência)'

    elif result_0 == unsat and result_1 == sat:
        status = 'solicitação reprovada (alto risco de inadimplência)'

    elif result_0 == sat and result_1 == sat:
        status = 'ambiguous'

    else:
        status = 'unknown'

    missing = identify_missing_features(sample, variables)
    return {
        'class_0': str(result_0),
        'class_1': str(result_1),
        'status': status,
        'input_type': 'complete' if not missing else 'incomplete',
        'missing_features': missing if status == 'ambiguous' else 'Nenhuma',
    }


def identify_missing_features(sample, variables):

    missing_features = sorted(set(variables) - set(sample) - IGNORED_FEATURES)

    for i, feature in enumerate(missing_features):

        if 'person_home_ownership_' in feature:
            missing_features[i] = 'person_home_ownership'

        if 'loan_intent_' in feature:
            missing_features[i] = 'loan_intent'

    return set(missing_features)