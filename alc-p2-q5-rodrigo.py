import numpy as np


def imagem_espelhada(v, a, b):
    """
    Retorna a imagem espelhada do vetor v em relação ao plano
    gerado pelos vetores a e b, passando pela origem.

    Os três argumentos podem ser fornecidos como vetores coluna
    ou vetores unidimensionais. O retorno é um vetor coluna.

    Os vetores a e b devem ser linearmente independentes.
    """

    v = np.asarray(v, dtype=float).reshape(-1, 1)
    a = np.asarray(a, dtype=float).reshape(-1, 1)
    b = np.asarray(b, dtype=float).reshape(-1, 1)

    if v.shape != a.shape or v.shape != b.shape:
        raise ValueError("Os três vetores devem ter a mesma dimensão.")

    norma_a = np.linalg.norm(a)

    if np.isclose(norma_a, 0.0):
        raise ValueError(
            "O primeiro vetor gerador do plano não pode ser nulo."
        )

    # Primeiro vetor ortonormal do plano
    q1 = a / norma_a

    # Gram-Schmidt para obter o segundo vetor ortonormal
    b_ort = b - (q1.T @ b)[0, 0] * q1
    norma_b_ort = np.linalg.norm(b_ort)

    if np.isclose(norma_b_ort, 0.0):
        raise ValueError(
            "Os vetores geradores do plano devem ser linearmente independentes."
        )

    q2 = b_ort / norma_b_ort

    # Projeção ortogonal de v sobre o plano
    projecao = (
        (q1.T @ v)[0, 0] * q1
        + (q2.T @ v)[0, 0] * q2
    )

    # Reflexão em relação ao plano
    return 2.0 * projecao - v


if __name__ == "__main__":
    # Teste simples: reflexão em relação ao plano xy
    v = np.array([[2.0], [3.0], [4.0]])
    a = np.array([[1.0], [0.0], [0.0]])
    b = np.array([[0.0], [1.0], [0.0]])

    resultado = imagem_espelhada(v, a, b)

    print("Vetor original:")
    print(v)

    print("\nVetor espelhado:")
    print(resultado)
