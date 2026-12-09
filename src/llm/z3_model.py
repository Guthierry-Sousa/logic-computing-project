import json
from pathlib import Path
import pandas as pd

from src.logic.constraints import (
    create_categorical_constraints, create_domains, create_relational_constraints,
)
from src.logic.rules import create_rules_class, condition_to_z3, rule_to_z3
from src.logic.variables import create_dict_feature_and_type

ROOT_DIR = Path(__file__).resolve().parents[2] 


def initialize_logic(data, rules):
    variables = create_dict_feature_and_type(data)
    domains = create_domains(variables)
    categorical_constraints = create_categorical_constraints(variables)
    relational_constraints = create_relational_constraints(variables)

    conditions_z3 = [condition_to_z3(rule, variables) for rule in rules]
    rules_z3 = rule_to_z3(conditions_z3=conditions_z3)
    class_0, class_1 = create_rules_class(rules_z3=rules_z3, rules=rules)

    return {
        "variables": variables,
        "domains": domains,
        "categorical_constraints": categorical_constraints,
        "relational_constraints": relational_constraints,
        "class_0": class_0,
        "class_1": class_1,
    }


def load_logic_context():
    
    with open(ROOT_DIR / "results" / "tree_rules.json") as f:
        rules = json.load(f)
    data = pd.read_csv(ROOT_DIR / "data" / "processed" / "credit_risk_processed.csv")
    return initialize_logic(data, rules)