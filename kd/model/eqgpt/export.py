"""Explicit 1D adapter for EqGPT's coefficient-free native structures.

Coefficients use the same surrogate samples, column deduplication, finite-row
filter and least-squares sign convention as calculate_reward. This is not the
upstream PINN coefficient-refinement stage.
"""
import numpy as np
import sympy as sp

from .reward import delete_duplicate
from .vocab import id2word, word2id

EVOLUTION_TERMS = {
    'u': 'u', 'u^2': 'u**2', 'u^3': 'u**3',
    'ux': 'u_x', 'ux^2': 'u_x**2', 'uxx': 'u_xx', 'uxxx': 'u_xxx',
    'x': 'x', 'x^2': 'x**2', 't': 't',
    'sinx': 'sin(x)', 'sint': 'sin(t)', 'sin(u)': 'sin(u)',
}


def evolution_mask(mask, spatial_terms):
    """Keep operators and the declared RHS terms; u_t is supplied as prefix."""
    selected = set(spatial_terms)
    if not selected or selected - EVOLUTION_TERMS.keys():
        raise ValueError('Unsupported or empty EqGPT evolution RHS library')
    result = mask.clone()
    for index, word in enumerate(id2word):
        if index > word2id['S'] and word not in selected:
            result[index] = 0
    return result


def fit_evolution_rhs(sentence, words2value):
    """Export u_t=RHS using cached surrogate values, without test observations."""
    sentence = delete_duplicate(sentence)
    terms, operators = sentence[::2], sentence[1::2]
    if not operators or len(terms) != len(operators):
        raise ValueError('Incomplete EqGPT structure')
    if terms[0] != word2id['ut'] or operators[0] != word2id['+']:
        raise ValueError('Explicit EqGPT export requires a standalone u_t target')
    values, expressions = [], []
    column, expression, divide_next = 1, sp.Integer(1), False
    for term, operator in zip(terms, operators):
        word = id2word[term]
        if word != 'ut' and word not in EVOLUTION_TERMS:
            raise ValueError('Term outside declared explicit EqGPT grammar: '+word)
        if word == 'ut' and values:
            raise ValueError('Time derivative on EqGPT RHS')
        value = np.asarray(words2value[word]).reshape(-1)
        symbolic = sp.Symbol('u_t') if word == 'ut' else sp.sympify(EVOLUTION_TERMS[word])
        with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
            column = column / value if divide_next else column * value
        expression = expression / symbolic if divide_next else expression * symbolic
        divide_next = False
        if operator in {word2id['+'], word2id['E']}:
            values.append(column)
            expressions.append(expression)
            column, expression = 1, sp.Integer(1)
        elif operator == word2id['/']:
            divide_next = True
        elif operator != word2id['*']:
            raise ValueError('Invalid EqGPT operator')
    if operators[-1] != word2id['E']:
        raise ValueError('Unterminated EqGPT structure')
    # Match reward.delete_duplicate_columns, retaining the corresponding symbols.
    kept = []
    for i, value in enumerate(values):
        if not any(value.tolist() == values[j].tolist() for j in kept):
            kept.append(i)
    design = np.column_stack([values[i] for i in kept])
    design = design[np.isfinite(design).all(axis=1)]
    if design.shape[0] == 0 or design.shape[1] < 2:
        raise ValueError('No nondegenerate finite EqGPT regression design')
    coefficients, _, rank, _ = np.linalg.lstsq(design[:, 1:], -design[:, 0], rcond=None)
    if not np.isfinite(coefficients).all():
        raise ValueError('Nonfinite EqGPT regression coefficients')
    rhs_coefficients = -coefficients
    rhs_terms = [expressions[i] for i in kept[1:]]
    rhs = sp.Add(*[sp.Float(float(c), 17) * term for c, term in zip(rhs_coefficients, rhs_terms)])
    return {'expression': str(rhs), 'rhs_terms': list(map(str, rhs_terms)),
            'rhs_coefficients': rhs_coefficients.tolist(), 'rank': int(rank),
            'finite_rows': int(len(design)), 'total_rows': int(len(values[0])),
            'coefficient_source': 'native_reward_surrogate_least_squares'}


def export_pinn_evolution(sentence, refinement):
    """Export the fixed refined structure with its final PINN coefficients."""
    from .pinn import structure_groups
    groups = structure_groups(sentence)
    if groups[0] != [('ut', '*')]:
        raise ValueError('Explicit EqGPT PINN export requires standalone u_t')
    coefficients = refinement['coefficients']
    if coefficients is None or len(coefficients) != len(groups) - 1:
        raise ValueError('No completed EqGPT PINN coefficient update')
    expressions = []
    for group in groups[1:]:
        expression = sp.Integer(1)
        for word, operation in group:
            if word not in EVOLUTION_TERMS:
                raise ValueError('Term outside declared explicit EqGPT grammar: ' + word)
            term = sp.sympify(EVOLUTION_TERMS[word])
            expression = expression / term if operation == '/' else expression * term
        expressions.append(expression)
    rhs = sp.Add(*[sp.Float(float(c), 17) * term for c, term in zip(coefficients, expressions)])
    return dict(expression=str(rhs), rhs_terms=list(map(str, expressions)),
                rhs_coefficients=coefficients, rank=refinement['rank'],
                finite_rows=refinement['n_observations'], total_rows=refinement['n_observations'],
                coefficient_source='pinn_' + refinement['coefficient_solver'],
                refinement_version=refinement['version'], epochs_completed=refinement['epochs_completed'])
