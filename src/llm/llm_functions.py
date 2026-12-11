import json
import ollama
from z3 import is_bool, is_int
from src.classification.check import check_possible_classes
from src.logic.counterfactual import create_counterfactual
from src.logic.optimize import max_loan_amount

MODEL = 'qwen3:4b'

CATEGORICAL_GROUPS = {
    "person_home_ownership": ["RENT", "OWN", "MORTGAGE", "OTHER"],
    "loan_intent": ["EDUCATION", "MEDICAL", "VENTURE", "PERSONAL",
                    "DEBTCONSOLIDATION", "HOMEIMPROVEMENT"],
}

ORDINAL_MAPS = {
    "loan_grade": {"A": 1, "B": 2, "C": 3, "D": 4, "E": 5, "F": 6, "G": 7},
}
ORDINAL_INV = {k: {v: s for s, v in m.items()} for k, m in ORDINAL_MAPS.items()}

TARGET = "loan_status"         
DERIVED = {"loan_percent_income"} 

FEATURE_DESCRIPTIONS = {
    "person_age": "Idade do solicitante, em anos",
    "person_income": "Renda anual, em dólares",
    "person_emp_length": "Tempo de emprego, em anos",
    "loan_amnt": "Valor do empréstimo solicitado, em dólares",
    "loan_int_rate": "Taxa de juros do empréstimo, em % ao ano",
    "cb_person_cred_hist_length": "Tempo de histórico de crédito, em anos",
    "cb_person_default_on_file": "Já teve inadimplência registrada: 1 = sim, 0 = não",
    "person_home_ownership": "Moradia: RENT (aluguel), OWN (própria quitada), MORTGAGE (financiada), OTHER (outra)",
    "loan_intent": "Finalidade: EDUCATION, MEDICAL (saúde), VENTURE (negócio), PERSONAL, DEBTCONSOLIDATION (quitar dívidas), HOMEIMPROVEMENT (reforma)",
    "loan_grade": "Classificação de risco do empréstimo, de A (menor risco) a G (maior risco)",
}

SYSTEM_PROMPT = """Você é um assistente de análise de riscos de empréstimos. Responda sempre em português.

REGRAS:
1. A decisão (baixo risco/alto risco) vem EXCLUSIVAMENTE da ferramenta `avaliar_emprestimo`.
   Nunca decida, estime ou sugira probabilidades por conta própria.
2. Extraia da conversa apenas valores que o usuário disse explicitamente.
   NUNCA invente, assuma ou use valores padrão para campos não informados. Nunca exiba calculos internos aos usuários.
3. A cada chamada, inclua TODOS os dados já informados em turnos anteriores.
4. Interprete o campo `status` do resultado:
   - 'solicitação aprovada (baixo risco...)' ou 'solicitação reprovada (alto risco...)':
     comunique a decisão de forma clara e cordial.
   - 'ambiguous': informe que, com os dados atuais, NÃO é possível determinar a
     decisão e peça os campos de `missing_features`.
   - 'invalid_input' / 'erro_de_entrada': explique o problema e peça correção.
   - 'unknown': informe que não foi possível chegar a uma conclusão.
5. Não revele nomes internos de variáveis; use linguagem natural.
6. Se o usuário não pedir um empréstimo, responda normalmente sem chamar a ferramenta.
7. Se a solicitação foi reprovada, ofereça mostrar o que mudar para ser aprovada.
   Só chame `gerar_contrafactual` se o usuário aceitar ou perguntar.
8. Ao explicar o contrafactual, use APENAS os valores do campo `alteracoes`
   (original -> novo). Não invente outras sugestões.
9. Se o usuário perguntar o MAIOR valor que pode pedir, chame `calcular_valor_maximo`
   (não use `avaliar_emprestimo` e não calcule o valor você mesmo).
   - 'ok': informe `valor_maximo`. Se `limite_do_dataset` for true, diga que é o maior
     valor que o modelo analisa. Se `ha_valores_menores_reprovados` for true, avise
     que nem todo valor abaixo do máximo é aprovado.
   - 'incomplete_input': peça os campos de `missing_features`.
   - 'no_approval_possible': diga que nenhum valor seria aprovado com esses dados.
10. Se perceber que faltam informações sobre os dados (informações incompletas), mesmo assim chame a ferramenta mais apropriada pois apenas com essas informações pode funcionar.
11. Inclua todos os dados informados pelo usuário, não deixe passar nenhum.
"""


class Session:
    def __init__(self):
        self.last_sample = None
        self.last_status = None

    @property
    def rejected(self):
        return self.last_status is not None and "reprovada" in self.last_status


def _group_of(var_name):
    for group in CATEGORICAL_GROUPS:
        if var_name.startswith(group + "_"):
            return group
    return None


def clean_args(args):
    return {k: v for k, v in args.items()
            if v is not None and v != "" and v != "null"}


def build_tool_properties(variables):
    props = {}
    for name, var in variables.items():
        if name == TARGET or name in DERIVED or name in ORDINAL_MAPS or _group_of(name):
            continue
        if is_bool(var):
            prop = {"type": "boolean"}
        elif is_int(var):
            prop = {"type": "integer"}
        else:
            prop = {"type": "number"}
        prop["description"] = FEATURE_DESCRIPTIONS.get(name, name)
        props[name] = prop

    for group, options in CATEGORICAL_GROUPS.items():
        props[group] = {"type": "string", "enum": options,
                        "description": FEATURE_DESCRIPTIONS.get(group, group)}
    for key, mapping in ORDINAL_MAPS.items():
        props[key] = {"type": "string", "enum": list(mapping),
                      "description": FEATURE_DESCRIPTIONS.get(key, key)}
    return props


def args_to_sample(args, variables):
    sample = {}
    for key, value in args.items():
        if key in CATEGORICAL_GROUPS:
            if value not in CATEGORICAL_GROUPS[key]:
                raise ValueError(f"Valor inválido para {key}: {value}")
            for opt in CATEGORICAL_GROUPS[key]:
                var_name = f"{key}_{opt}"
                if var_name not in variables:
                    continue
                active = (opt == value)
                sample[var_name] = active if is_bool(variables[var_name]) else int(active)
        elif key in ORDINAL_MAPS:
            if value not in ORDINAL_MAPS[key]:
                raise ValueError(f"Valor inválido para {key}: {value}")
            sample[key] = ORDINAL_MAPS[key][value]
        else:
            if key not in variables:
                raise ValueError(f"Campo desconhecido: {key}")
            if not isinstance(value, (int, float, bool)):
                raise ValueError(f"Valor inválido para {key}: {value!r}")
            sample[key] = value

    if ("loan_amnt" in sample and "person_income" in sample
            and "loan_percent_income" in variables and sample["person_income"]):
        sample["loan_percent_income"] = sample["loan_amnt"] / sample["person_income"]
    return sample


def humanize(changes):
    out = {}
    for feature, ch in changes.items():
        group = _group_of(feature)
        if group:
            if ch["new"] in (1, True):
                out[group] = {"novo": feature[len(group) + 1:]}
            continue
        if feature in ORDINAL_INV:
            out[feature] = {"original": ORDINAL_INV[feature][ch["original"]],
                            "novo": ORDINAL_INV[feature][ch["new"]]}
        else:
            out[feature] = {"original": ch["original"], "novo": ch["new"]}
    return out


def avaliar_emprestimo(args, session, variables, domains, categorical_constraints,
                       relational_constraints, class_0, class_1, **_):
    try:
        sample = args_to_sample(clean_args(args), variables)
        result = check_possible_classes(
            sample, variables, domains, categorical_constraints,
            relational_constraints, class_0, class_1
        )
    except ValueError as e:
        session.last_sample, session.last_status = None, None
        return {"status": "erro_de_entrada", "message": str(e)}

    if isinstance(result.get("missing_features"), set):
        result["missing_features"] = sorted(result["missing_features"])

    session.last_sample = sample
    session.last_status = result["status"]
    return result


def gerar_contrafactual(session, **logic_context):
    if not session.rejected or session.last_sample is None:
        return {"status": "nao_permitido",
                "message": "Só disponível para solicitações reprovadas."}

    changes = create_counterfactual(session.last_sample, logic_context)
    if changes is None:
        return {"status": "sem_solucao"}
    return {"status": "ok", "alteracoes": humanize(changes)}

def calcular_valor_maximo(args, variables, domains, categorical_constraints,
                          class_0, class_1, **_):
    args = clean_args(args)
    args.pop("loan_amnt", None)
    try:
        sample = args_to_sample(args, variables)
        result = max_loan_amount(sample, variables, domains, categorical_constraints,
                                 class_0, class_1)
    except ValueError as e:
        return {"status": "erro_de_entrada", "message": str(e)}

    if result["status"] == "incomplete_input":
        missing = sorted({_group_of(f) or f for f in result["missing"]})
        return {"status": "incomplete_input", "missing_features": missing}
    if result["status"] == "ok":
        return {"status": "ok",
                "valor_maximo": result["value"],
                "limite_do_dataset": result["dataset_limit"],
                "ha_valores_menores_reprovados": result["has_rejected_below"]}
    return result


def make_max_tool(evaluate_tool):
    props = dict(evaluate_tool["function"]["parameters"]["properties"])
    props.pop("loan_amnt", None)

    return {
        "type": "function",
        "function": {
            "name": "calcular_valor_maximo",
            "description": (
                "OBRIGATÓRIO quando o usuário perguntar pelo maior valor "
                "de empréstimo que pode solicitar, pelo limite máximo de "
                "crédito ou por quanto pode pegar emprestado mantendo baixo "
                "risco de inadimplência. Calcula o maior loan_amnt possível "
                "mantendo as demais características informadas. "
                "Não utilize avaliar_emprestimo para essa finalidade. "
                "Envie apenas os campos explicitamente informados pelo usuário."
            ),
            "parameters": {
                "type": "object",
                "properties": props,
                "required": []
            },
        },
    }

def make_tool(variables):
    return {
        "type": "function",
        "function": {
            "name": "avaliar_emprestimo",
            "description": (
                "Verifica se uma solicitação de empréstimo é aprovada, reprovada ou "
                "indeterminada, usando o modelo de decisão formal (Z3). Envie apenas "
                "os campos que o usuário informou explicitamente; omita os demais."
            ),
            "parameters": {
                "type": "object",
                "properties": build_tool_properties(variables),
                "required": [],
            },
        },
    }


COUNTERFACTUAL_TOOL = {
    "type": "function",
    "function": {
        "name": "gerar_contrafactual",
        "description": (
            "Calcula as menores alterações nos dados do solicitante para que uma "
            "solicitação REPROVADA passe a ser aprovada. Use somente depois que "
            "avaliar_emprestimo retornou reprovada. Não recebe parâmetros."
        ),
        "parameters": {"type": "object", "properties": {}, "required": []},
    },
}


def available_tools(evaluate_tool, session):
    tools = [evaluate_tool, make_max_tool(evaluate_tool)]
    if session.rejected:
        tools.append(COUNTERFACTUAL_TOOL)
    return tools

def debug_tool_result(name, args, result):
    print(f"\n{'='*50}")
    print(f"TOOL: {name}")
    print(f"ARGUMENTOS: {json.dumps(args, ensure_ascii=False, indent=2)}")
    print(f"RETORNO DO Z3:")
    print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
    print(f"{'='*50}\n")


def chat_turn(messages, evaluate_tool, session, logic_context):
    while True:
        response = ollama.chat(
            model=MODEL,
            messages=[{"role": "system", "content": SYSTEM_PROMPT}] + messages,
            tools=available_tools(evaluate_tool, session),
            options={"temperature": 0, "num_ctx": 8192}
        )
        msg = response.message
        messages.append(msg)

        if not msg.tool_calls:
            return msg.content

        for call in msg.tool_calls:
            name = call.function.name
            args = dict(call.function.arguments)

            if name == "avaliar_emprestimo":
                out = avaliar_emprestimo(args, session=session, **logic_context)

            elif name == "calcular_valor_maximo":
                out = calcular_valor_maximo(args, **logic_context)

            elif name == "gerar_contrafactual":
                out = gerar_contrafactual(session=session, **logic_context)

            else:
                out = {"status": "erro", "message": "ferramenta desconhecida"}

            #debug_tool_result(name, args, out)

            messages.append({
                "role": "tool",
                "tool_name": name,
                "content": json.dumps(out, ensure_ascii=False, default=str),
            })