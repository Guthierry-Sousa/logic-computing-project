from z3 import *

def create_counterfactual(sample, variables, domains, categorical_constraints, relational_constraints, class_0,scales):
    optimizer = Optimize()

    new_variables = {feature: Const(feature + '_cf', variable.sort()) for feature, variable in variables.items()}

    substitutions = [(variables[feature], new_variables[feature]) for feature in variables]

    def replace_variables(expressions):
        return [substitute(expression, *substitutions) for expression in expressions]

    new_domains = replace_variables(domains)
    new_categorical = replace_variables(categorical_constraints)
    new_relational = replace_variables(relational_constraints)
    new_class_0 = substitute(class_0, *substitutions)

    optimizer.add(*new_domains)
    optimizer.add(*new_categorical)
    optimizer.add(*new_relational)
    optimizer.add(new_class_0)

    distances = []

    for feature, original_value in sample.items():

        variable = new_variables[feature]
        difference = variable - original_value

        if feature in scales:
            distance = If(difference >= 0, difference, -difference) / scales[feature]
        else:
            distance = If(variable != original_value, 1, 0)

        distances.append(distance)

    optimizer.minimize(Sum(distances))

    result = optimizer.check()

    if result != sat:
        return None

    model = optimizer.model()

    counterfactual = {}

    for feature, original_value in sample.items():

        new_value = model.eval(new_variables[feature])

        if is_int_value(new_value):
            new_value = new_value.as_long()

        elif is_rational_value(new_value):
            new_value = float(
                new_value.numerator_as_long() /
                new_value.denominator_as_long()
            )

        if new_value != original_value:

            counterfactual[feature] = {'original': original_value, 'new': new_value}

    return counterfactual





