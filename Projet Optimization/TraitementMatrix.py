import numpy as np


def traitement_matrix(x, example):


    # Prétraitement des données, transformation des matrices en matrices numpy

    x_matrix = [np.array(x[i].value) for i in range(1, len(x))]

    # Transformation des valeurs négatives en valeurs positives pour utiliser la loi binomiale

    for p in range(len(x_matrix)):
        for i in range(len(x_matrix[p])):
            for j in range(len(x_matrix[p][i])):
                if x_matrix[p][i][j] is None:
                    x_matrix[p][i][j] = 0
                elif x_matrix[p][i][j] <= 0:
                    x_matrix[p][i][j] = 0
                elif x_matrix[p][i][j] >= 1:
                    x_matrix[p][i][j] = 1

    x_binomial = []

    # transformation de la matrice en loi binomiale, si la somme de la ligne est égale à 1, on met à 1 la valeur la plus
    # grande, sinon on met à 0

    for p in range(len(x_matrix)):
        x_binomial.append([])
        for i in range(len(x_matrix[p])):
            x_binomial[p].append([])
            if np.round(sum(x_matrix[p][i]), 1) == 1:
                x_binomial[p][i] = [0] * len(x_matrix[p][i])
                x_binomial[p][i][np.argmax(x_matrix[p][i])] = 1
            else:
                x_binomial[p][i] = x_matrix[p][i]

    x_binomial = [np.random.binomial(1, x_binomial[i]) for i in range(len(x_matrix))]

    # Post Traitement des matrices de lois binomiales, si plusieurs valeurs sont égales à 1 sur la ligne d'un bureau,
    # on garde cellea vec la plus grande probabilité, idem pour les colonnes

    for p in range(len(x_binomial)):
        for i in range(len(x_binomial[p])):  # Pour chaque bureau
            if sum(x_binomial[p][i]) > 1:  # Il y a plusieurs 1 sur cette ligne

                # On récupère les indices des 1
                indices = np.where(x_binomial[p][i] == 1)[0]
                # On récupère les probas correspondantes
                probas = x_matrix[p][i, indices]
                # On garde l'indice du 1 avec la plus grande proba
                max_index = indices[np.argmax(probas)]
                # On met les autres à 0
                for j in indices:
                    if j != max_index:
                        x_binomial[p][i, j] = 0

        for j in range(len(x_binomial[p][0])):  # Pour chaque colonne, c-a-d pour chaque
            # bureau se déplaçant vers celui la (bureau j)
            if sum(x_binomial[p][:, j]) > 1:  # Il y a plusieurs 1 sur cette colonne

                # On récupère les indices des 1
                indices = np.where(x_binomial[p][:, j] == 1)[0]
                # On récupère les probas correspondantes
                probas = x_matrix[p][indices, j]
                # On garde l'indice du 1 avec la plus grande proba
                max_index = indices[np.argmax(probas)]
                # On met les autres à 0
                for i in indices:
                    if i != max_index:
                        x_binomial[p][i, j] = 0

    moves = []
    print("\nPlan des Déplacements:")
    for p in range(len(x_binomial)):
        moves.append([])
        print(f"\nPhase {p + 1} :\n")
        for i in range(len(example["offices"])):
            for j in range(len(example["offices"])):
                if x_binomial[p][i, j] == 1:
                    office = example["offices"][i]
                    new_office = example["offices"][j]
                    print(f"Office {office} moves to office {new_office}")
                    moves[p].append((example["offices"][i], example["offices"][j]))

    return x_binomial, moves
