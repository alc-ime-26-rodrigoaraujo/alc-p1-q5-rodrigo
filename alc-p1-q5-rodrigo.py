import numpy as np


def resolve_lu(A, b):
    """
    Resolve o sistema linear Ax = b utilizando
    decomposicao LU sem pivotamento.

    Retorna, nesta ordem:
        L, U, x
    """

    # -----------------------------------------------------
    # Conversao das entradas
    # -----------------------------------------------------

    A = np.array(A, dtype=float)
    b = np.array(b, dtype=float)

    # -----------------------------------------------------
    # Verificacao da matriz A
    # -----------------------------------------------------

    if A.ndim != 2:
        raise Exception(
            "A entrada A deve ser uma matriz."
        )

    if A.shape[0] != A.shape[1]:
        raise Exception(
            "A matriz A deve ser quadrada."
        )

    n = A.shape[0]

    # -----------------------------------------------------
    # Tratamento do vetor b
    # -----------------------------------------------------

    if b.ndim == 1:

        if b.shape[0] != n:
            raise Exception(
                "O vetor b possui tamanho incompatível com A."
            )

        b_aux = np.zeros(n)

        for i in range(n):
            b_aux[i] = b[i]

        b = b_aux

    elif b.ndim == 2:

        if b.shape[0] != n or b.shape[1] != 1:
            raise Exception(
                "O vetor b deve possuir dimensao n x 1."
            )

        b_aux = np.zeros(n)

        for i in range(n):
            b_aux[i] = b[i, 0]

        b = b_aux

    else:

        raise Exception(
            "O vetor b possui formato invalido."
        )

    # -----------------------------------------------------
    # Inicializacao de L e U
    # -----------------------------------------------------

    L = np.eye(n)

    U = np.array(A, dtype=float)

    # -----------------------------------------------------
    # Decomposicao LU
    # -----------------------------------------------------

    for k in range(n - 1):

        # Teste do pivo
        if U[k, k] == 0:

            raise Exception(
                "Pivo nulo encontrado. "
                "Utilize uma funcao alternativa "
                "com pivotamento para resolver o sistema."
            )

        # Eliminacao das linhas abaixo do pivo
        for i in range(k + 1, n):

            # Multiplicador da eliminacao
            m = U[i, k] / U[k, k]

            # O multiplicador e armazenado em L
            L[i, k] = m

            # Atualizacao da linha de U
            for j in range(k, n):

                U[i, j] = (
                    U[i, j]
                    - m * U[k, j]
                )

    # Verifica o ultimo pivo
    if U[n - 1, n - 1] == 0:

        raise Exception(
            "Pivo nulo encontrado. "
            "Utilize uma funcao alternativa "
            "com pivotamento para resolver o sistema."
        )

    # -----------------------------------------------------
    # Substituicao progressiva
    # Resolver Ly = b
    # -----------------------------------------------------

    y = np.zeros(n)

    for i in range(n):

        soma = 0.0

        for j in range(i):

            soma = soma + L[i, j] * y[j]

        y[i] = (
            b[i] - soma
        ) / L[i, i]

    # -----------------------------------------------------
    # Substituicao regressiva
    # Resolver Ux = y
    # -----------------------------------------------------

    x = np.zeros(n)

    for i in range(n - 1, -1, -1):

        if U[i, i] == 0:

            raise Exception(
                "Elemento nulo encontrado na diagonal de U. "
                "Utilize uma funcao alternativa "
                "para resolver o sistema."
            )

        soma = 0.0

        for j in range(i + 1, n):

            soma = soma + U[i, j] * x[j]

        x[i] = (
            y[i] - soma
        ) / U[i, i]

    # -----------------------------------------------------
    # Retorno exigido pelo enunciado
    # -----------------------------------------------------

    return L, U, x


# =========================================================
# TESTE
# =========================================================

A = np.array([
    [2,  1, 1],
    [4, -6, 0],
    [-2, 7, 2]
], dtype=float)

b = np.array([
    5,
    -2,
    9
], dtype=float)


L, U, x = resolve_lu(A, b)


print("Matriz L:")
print(L)

print("\nMatriz U:")
print(U)

print("\nSolucao x:")
print(x)