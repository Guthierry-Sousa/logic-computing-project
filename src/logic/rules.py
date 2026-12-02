from z3 import *

def condition_to_z3(rule, variables):

    """Transforma uma condição da árvore em uma expressão lógica do z3"""

    conditions = []

    for feature, operator, threshold in rule['conditions']:

        variable = variables[feature]

        if variable.sort() == RealSort():
            threshold = RealVal(str(threshold))

        elif variable.sort() == IntSort():
            threshold = IntVal(int(threshold))

        if operator == '<=':
            condition = variable <= threshold

        elif operator == '>':
            condition = variable > threshold

        elif operator == '==':
            condition = variable == threshold

        else:
            raise ValueError(
                f"Operador desconhecido: {operator}"
            )

        conditions.append(condition)

    return conditions

def rule_to_z3(conditions_z3):

    """Cada regra é transformada em uma conjunção de condições do caminho da raiz até a folha"""

    rules_z3 = []

    for rule in conditions_z3:

        rules_z3.append(And(*rule))

    return rules_z3

def create_rules_class(rules_z3, rules):

    class_0 = []
    class_1 = []

    for rule_z3, rule in zip(rules_z3, rules):


        if rule['class'] == 0:
            
            class_0.append(rule_z3)

        else:

            class_1.append(rule_z3)

    return Or(class_0), Or(class_1)