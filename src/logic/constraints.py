from z3 import *

def create_categorical_constraints(variables):

    """Adiciona restrições para variáveis categóricas, exigindo que exatamente uma categoria esteja ativa"""    

    constraints = []

    home_ownership = [variables[name] for name in variables if name.startswith('person_home_ownership_')]

    loan_intent = [variables[name] for name in variables if name.startswith('loan_intent_')]

    for variable in home_ownership + loan_intent:

        constraints.append(variable >= 0)
        constraints.append(variable <= 1)

    constraints.append(Sum(home_ownership) == 1)
    constraints.append(Sum(loan_intent) == 1)

    return constraints

def create_domains(variables):

    """Adiciona restrições para garantir que as variáveis tenham valores válidos"""

    domains = []

    for feature, variable in variables.items():

        if feature == 'person_age':
            domains.append(variable >= 18)
            domains.append(variable < 110)

        elif feature == 'person_income':
            domains.append(variable > 0)

        elif feature == 'person_emp_length':
            domains.append(variable >= 0)

        elif feature == 'loan_grade':
            domains.append(variable >= 1)
            domains.append(variable <= 7)

        elif feature == 'loan_amnt':
            domains.append(variable >= 0)

        elif feature == 'loan_int_rate':
            domains.append(variable > 0)

        elif feature == 'loan_percent_income':
            domains.append(variable >= 0)

        elif feature == 'cb_person_default_on_file':
            domains.append(variable >= 0)
            domains.append(variable <= 1)

        elif feature == 'cb_person_cred_hist_length':
            domains.append(variable >= 0)

    return domains

def create_relational_constraints(variables, tol = '0.005'):

    """Adiciona restrições entre features"""

    relational_constraints = []

    relational_constraints.append(
    Abs(
        variables['loan_percent_income'] -
        ToReal(variables['loan_amnt']) / ToReal(variables['person_income'])) <= RealVal(tol))

    return relational_constraints

