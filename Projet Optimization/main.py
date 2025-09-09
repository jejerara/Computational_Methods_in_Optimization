import cvxpy as cp
import numpy as np
import AffichageGraphique
import TraitementMatrix


def linear_programming_model(offices, phases, ferme, initial_allocation, final_allocation, K, linked_offices,
                             departments):
    n = len(offices)  # number of offices
    P = len(phases)  # number of phases

    x = []
    for p in range(P):
        x.append(cp.Variable((n, n), boolean=True))
    e = cp.Variable(
        (n, P))  # e[i][p] is which office is in office i at phase p
    o = cp.Variable((n, P))  # o[i][p] indicates if office i is occupied at phase p

    # Define the constraints
    constraints = []

    # Constraint 0 : bound the variables

    for i in range(n):
        for p in range(P):
            constraints.append(o[i, p] <= 1)
            constraints.append(o[i, p] >= 0)

    for i in range(n):
        for p in range(P):
            constraints.append(e[i, p] >= 0)
            constraints.append(e[i, p] <= n)

    for i in range(n):
        for p in range(P):
            constraints.append(x[p][i, :] <= 1)
            constraints.append(x[p][i, :] >= 0)

    # ------------------------------------------ COntraintes sur x --------------------------------
    # Constraint 1: An office can only move to at most one other office during a given phase
    for i in range(n):  # i is the office that moves
        for p in range(P):  # p is the phase , n is the number of offices

            constraints.append(cp.sum(x[p][i, :]) <= 1)

    # Constraint 2: An office can only receive at most one other office during a given phase
    for j in range(n):
        for p in range(P):
            constraints.append(cp.sum(x[p][:, j]) <= 1)

    w = []
    for p in range(P):
        w.append(cp.Variable((n, n)))

    # Constraint 3: An office can't move to an office that is already occupied et dont l'occupant ne bouge pas durant la phase
    for i in range(n):
        for j in range(n):
            for p in range(P):
                # constraints.append(x[p][i,j] <= 1-o[j,p-1] * (1 - sum(x[p][j,k]) for k in range(n)))
                # 1 - w ,  1 - uv
                # u = o[j,p-1], v = 1 - sum(x[p][j,k]) for k in range(n)
                constraints.append(w[p][i, j] <= o[j, p - 1])
                constraints.append(w[p][i, j] <= 1 - sum(x[p][j, k] for k in range(n)))
                constraints.append(w[p][i, j] >= o[j, p - 1] - sum(x[p][j, k] for k in range(n)))
                constraints.append(w[p][i, j] >= 0)
                constraints.append(x[p][i, j] <= 1 - w[p][i, j])

    # Constraint 4 : if i == j then x[p][i,j] = 0
    for i in range(n):
        for p in range(1, P):
            constraints.append(x[p][i, i] == 0)

    # Constraint 5 :  Interdire déménagements vers bureaux fermés à chaque phase
    for i in range(n):
        for j in range(n):
            for p in range(P):
                if ferme.get((offices[i], p)) == 1:
                    constraints.append(x[p][j, i] == 0)

    # # Constraint 6 : Tous les bureaux de l'aile qui est fermé doivent déménager
    for i in range(n):
        for p in range(1, P):  # A la phase 0 aucune ail n'est fermée
            if ferme.get((offices[i], p)) == 1:
                constraints.append(cp.sum(x[p][i, :]) >= 1)
                constraints.append(o[i, p] == 0)

    # Constraint 7 : An office can only move when he is occupied at the previous phase
    for i in range(n):
        for p in range(1, P):
            constraints.append(x[p][i, :] <= o[i, p - 1])

    # # ------------------------------------------ COntraintes sur o --------------------------------

    # Constraint 8 : At phase 0 every office is occupied except the office none
    for i in range(n):
        if initial_allocation[offices[i]] == 0:
            constraints.append(o[i, 0] == 0)
        else:
            constraints.append(o[i, 0] == 1)

    # Constraint 9 : when office i receive an office at phase p, then o[i,p] = 1
    for i in range(n):
        for p in range(P):
            for j in range(n):
                constraints.append(o[i, p] >= x[p][j, i])

    # Constraint 10 : if o[i,p-1] == 1 and x[i*n+j,p] == 0 then o[i,p] = 1 (pas de déménagement, donc le bureau reste occupé)

    for i in range(n):
        for p in range(1, P):
            constraints.append(o[i, p] >= o[i, p - 1] - cp.sum(x[p][i, :]))

    # Constraint 11 : The occupation of the office at the end of the last phase depends on the final allocation
    for i in range(n):
        if not final_allocation[offices[i]] == 0:  # If the office is empty we don't add the constraint
            constraints.append(o[i, P - 1] == 1)
        else:
            constraints.append(o[i, P - 1] == 0)

    # Constraint 12 : at each phase, exactly K office are empties ,lier à la contrainte 18
    for p in range(P):
        constraints.append(sum(o[:, p]) == n - K)

    # # ------------------------------------------ COntraintes sur e --------------------------------

    # Constraint 13 : at phase 0 every occupant is in his office except the office none
    for i in range(n):
        if not initial_allocation[offices[i]] == 0:  # If the office is empty we don't add the constraint
            # print("on rentre dans le else pour ", offices[i])
            constraints.append(e[i, 0] == initial_allocation[offices[i]])
        else:
            constraints.append(e[i, 0] == 0)

    # Constraint 14 : The position of the office at the end of the last phase is the same as the first phase, using
    # initial and final allocation
    for i in range(n):
        constraints.append(e[i, P - 1] == final_allocation[offices[i]])

    M = n + 1

    # # Constraint 15 : if the office i moves to office j at phase p then e[j,p] = e[i,p-1],
    # e_ip contains the occupant in office i at phase p
    for i in range(n):
        for j in range(n):
            for p in range(P):
                constraints.append(e[j, p] >= e[i, p - 1] - M * (1 - x[p][i, j]))
                constraints.append(e[j, p] <= e[i, p - 1] + M * (1 - x[p][i, j]))

    # # Constraint 16 : if the occupant in office i don't move at phase p then e[i,p] = e[i,p-1]
    for i in range(n):
        for p in range(1, P):
            constraints.append(e[i, p] >= e[i, p - 1] - M * cp.sum(x[p][i, :]))

    # # Constraint 17 : if o[i,p] = 0 then , e[i,p] = 0, lier avec la contrainte 20

    for i in range(n):
        for p in range(P):
            constraints.append(e[i, p] <= M * o[i, p])

    # Define the objective function
    objective = cp.Minimize(cp.sum(cp.sum(x)))

    # Define and solve the problem
    problem = cp.Problem(objective, constraints)
    # problem.solve(solver = cp.MOSEK,verbose = True)
    problem.solve(verbose=True)

    return x, e.value, o.value, problem


def linear_programming_model_continous(offices, phases, ferme, initial_allocation, final_allocation, K, linked_offices,
                                       departments):
    n = len(offices)  # number of offices
    P = len(phases)  # number of phases

    n = n  # nombre de bureaux occupés = 4
    x = []
    for p in range(P):
        x.append(cp.Variable((n, n)))
    e = cp.Variable(
        (n, P))  # e[i][p] is in which office is the occupant initially in office i at phase p
    o = cp.Variable((n, P))  # o[i][p] indicates if office i is occupied at phase p

    # Define the constraints
    constraints = []

    # Constraint 0 : bound the variables
    for i in range(n):
        for p in range(P):
            constraints.append(o[i, p] <= 1)
            constraints.append(o[i, p] >= 0)

    for i in range(n):
        for p in range(P):
            constraints.append(e[i, p] >= 0)
            constraints.append(e[i, p] <= n - 1)

    for i in range(n):
        for p in range(P):
            constraints.append(x[p][i, :] <= 1)
            constraints.append(x[p][i, :] >= 0)

    # ------------------------------------------ COntraintes sur x --------------------------------

    # Constraint 1: An office can only move to at most one other office during a given phase
    for i in range(n):  # i is the office that moves
        for p in range(P):  # p is the phase , n is the number of offices
            constraints.append(cp.sum(x[p][i, :]) <= 1)

    # Constraint 2: An office can only receive at most one other office during a given phase
    for j in range(n):
        for p in range(P):
            constraints.append(cp.sum(x[p][:, j]) <= 1)

    w = []
    for p in range(P):
        w.append(cp.Variable((n, n)))

    # Constraint 3: An office can't move to an office that is already occupied et dont l'occupant ne bouge pas durant la phase
    for i in range(n):
        for j in range(n):
            for p in range(P):
                # constraints.append(x[p][i,j] <= 1-o[j,p-1] * (1 - sum(x[p][j,k]) for k in range(n)))
                # 1 - w ,  1 - uv
                # u = o[j,p-1], v = 1 - sum(x[p][j,k]) for k in range(n)
                constraints.append(w[p][i, j] <= o[j, p - 1])
                constraints.append(w[p][i, j] <= 1 - sum(x[p][j, k] for k in range(n)))
                constraints.append(w[p][i, j] >= o[j, p - 1] - sum(x[p][j, k] for k in range(n)))
                constraints.append(w[p][i, j] >= 0)
                constraints.append(x[p][i, j] <= 1 - w[p][i, j])

    # Constraint 4 : if i == j then x[p][i,j] = 0
    for i in range(n):
        for p in range(1, P):
            constraints.append(x[p][i, i] == 0)

    # Constraint 5 :  Interdire déménagements vers bureaux fermés à chaque phase
    for i in range(n):
        for j in range(n):
            for p in range(P):
                if ferme.get((offices[i], p)) == 1:
                    constraints.append(x[p][j, i] == 0)

    # # Constraint 6 : Tous les bureaux de l'aile qui est fermé doivent déménager
    for i in range(n):
        for p in range(1, P):  # A la phase 0 aucune ail n'est fermée
            if ferme.get((offices[i], p)) == 1:
                constraints.append(cp.sum(x[p][i, :]) >= 1)
                constraints.append(e[i, p] == 0)

    # Constraint 7 : An office can only move when he is occupied at the previous phase
    for i in range(n):
        for p in range(1, P):
            constraints.append(x[p][i, :] <= o[i, p - 1])

    # Constraint 19 : a  chaque phase,la somme de chaque x[i,j] est au moins égale à 1, il y'a forcement 1 deplacement
    for p in range(1, P):
        constraints.append(cp.sum(x[p]) >= 1)

    # # ------------------------------------------ COntraintes sur o --------------------------------

    # Constraint 8 : At phase 0 every office is occupied except the office none
    for i in range(n):
        if initial_allocation[offices[i]] == 0:
            constraints.append(o[i, 0] == 0)
        else:
            constraints.append(o[i, 0] == 1)

    # Constraint 9 : when office i receive an office at phase p, then o[i,p] = 1
    for i in range(n):
        for p in range(P):
            for j in range(n):
                constraints.append(o[i, p] >= x[p][j, i])

    # Constraint 10 : if o[i,p-1] == 1 and x[p][i,j] == 0 then o[i,p] = 1 (pas de déménagement, donc le bureau reste
    # occupé)
    for i in range(n):
        for p in range(1, P):
            constraints.append(o[i, p] >= o[i, p - 1] - cp.sum(x[p][i, :]))

    # Constraint 11: The occupation of the office at the end of the last phase depends on the final allocation
    for i in range(n):
        if not final_allocation[offices[i]] == 0:  # If the office is empty we don't add the constraint
            constraints.append(o[i, P - 1] == 1)
        else:
            constraints.append(o[i, P - 1] == 0)

    # Constraint 12 : at each phase, exactly K office are empties ,lier à la contrainte 18
    for p in range(P):
        constraints.append(sum(o[:, p]) == n - K)

    # # ------------------------------------------ COntraintes sur e --------------------------------

    # Constraint 13: at phase 0 every occupant is in his office except the office none
    for i in range(n):
        if not initial_allocation[offices[i]] == 0:  # If the office is empty we don't add the constraint
            # print("on rentre dans le else pour ", offices[i])
            constraints.append(e[i, 0] == initial_allocation[offices[i]])
        else:
            constraints.append(e[i, 0] == 0)

    # Constraint 14: The position of the office at the end of the last phase is the same as the first phase, using
    # initial and final allocation
    for i in range(n):
        constraints.append(e[i, P - 1] == final_allocation[offices[i]])

    M = n + 1

    # # Constraint 15 : if the office i moves to office j at phase p then e[j,p] = e[i,p-1],
    # e_ip contains the occupant in office i at phase p
    for i in range(n):
        for j in range(n):
            for p in range(P):
                constraints.append(e[j, p] >= e[i, p - 1] - M * (1 - x[p][i, j]))
                constraints.append(e[j, p] <= e[i, p - 1] + M * (1 - x[p][i, j]))

    # # Constraint 16 : if the occupant in office i don't move at phase p then e[i,p] = e[i,p-1]
    for i in range(n):
        for p in range(1, P):
            constraints.append(e[i, p] >= e[i, p - 1] - M * cp.sum(x[p][i, :]))

    # # Constraint 17 : if o[i,p] = 0 then , e[i,p] = 0, lier avec la contrainte 20

    for i in range(n):
        for p in range(P):
            constraints.append(e[i, p] <= M * o[i, p])

    # constraints 19 : la somme des e[i,p] pour chaque phase doit etre égale à 1+2+3+4
    for p in range(1, P):
        constraints.append(sum(e[:, p]) == sum(range(n - K + 1)))

    # Constraint 20 : if e[i,p-1] - j+1 = 0 then x[p][i,j] = 1
    for i in range(n):
        for j in range(n):
            constraints.append(sum(x[P - 1][i, :]) >= cp.abs(e[i, P - 2] - j + 1) / M)

    # # Constraint 25 : The occupants of the Student Association (initially in 'C1')
    # # are never in an office linked to an office containing the occupants of the Presidency ('A1')

    # Add new binary variable q for each phase to implement the constraint 25
    q = []  # q est la multiplication de chaque bureau avec un autre en prenant les valeurs de e
    for p in range(P):
        q.append(cp.Variable((n, n)))

    for p in range(P):
        for i in range(n):
            for j in range(n):
                constraints.append(q[p][i, j] >= 0)
                constraints.append(q[p][i, j] <= 1)

    for p in range(P):
        for office in offices:
            for linked_office in linked_offices[office]:
                constraints.append(q[p][offices.index(office), offices.index(linked_office)]
                                   <= e[offices.index(office), p] / M)
                constraints.append(q[p][offices.index(office), offices.index(linked_office)]
                                   <= e[offices.index(linked_office), p] / M)
                constraints.append(q[p][offices.index(office), offices.index(linked_office)]
                                   >= e[offices.index(office), p] / M + e[offices.index(linked_office), p] / M - 1)

    # ----------------------------------- Regles de MOSEK --------------------------------

    z = cp.Variable(n)
    for i in range(n):
        constraints.append(z[i] >= 0)
        constraints.append(z[i] <= 1)

    # #gap : ]-inf,2] U [4, +inf[
    eps = 1 / M  # On veut les valeurs differentes de 3, or pour modele continue il faut un epsilon, on choisit 1/M
    # pour dire les valeurs inférieur égale à 3-1 =2 et superieur égale à 3+1 = 4, on divise par M car les valeurs
    # sont entre 0 et 1 et divisé par M, # a voir si on veut entre 2.5 et 3.5 et donc on fait 0.5/M
    # Pourquoi 3 ? car on veut que les bureaux A1 et C1 ne soient jamais dans des bureaux liés , c'est à dire 3*1
    interdict_value = []

    for office1 in offices:
        for office2 in offices:
            if office1 in departments['Presidency']:
                if office2 in departments['Students association']:
                    interdict_value.append((offices.index(office2) + 1) * (offices.index(office1) + 1))

    for p in range(1, P):  # A la phase 0 dans l'exemple 2 les bureaux students association et presidency sont à côté
        for office in offices:
            for linked_office in linked_offices[office]:
                # constraints.append(q[p][offices.index(office), offices.index(linked_office)] >= 4/M - M*(1-z) + eps )
                # constraints.append(q[p][offices.index(office), offices.index(linked_office)] <= 2/M + M*z - eps )
                for value in interdict_value:
                    constraints.append(q[p][offices.index(office), offices.index(linked_office)]
                                       >= (value + 1) / M - M * (1 - z[offices.index(office)]) + eps)
                    constraints.append(q[p][offices.index(office), offices.index(linked_office)]
                                       <= (value - 1) / M + M * z[offices.index(office)] - eps)

    # ----------------------------------------------------------------------------------------------

    # Define the objective function
    objective = cp.Minimize(cp.sum(cp.sum(x)))

    # Define and solve the problem
    problem = cp.Problem(objective, constraints)
    # problem.solve(solver=cp.MOSEK,verbose = True)
    problem.solve(verbose=True)

    return x, e.value, o.value, problem


def quadratic_programming_model(offices, phases, ferme, initial_allocation, final_allocation, K, linked_offices,
                                departments, lambda_):
    n = len(offices)  # number of offices
    P = len(phases)  # number of phases

    x = []
    for p in range(P):
        x.append(cp.Variable((n, n), boolean=True))
    e = cp.Variable(
        (n, P))  # e[i][p] is which office is in office i at phase p
    o = cp.Variable((n, P))  # o[i][p] indicates if office i is occupied at phase p

    # Define the constraints
    constraints = []

    # Constraint 0 : bound the variables

    for i in range(n):
        for p in range(P):
            constraints.append(o[i, p] <= 1)
            constraints.append(o[i, p] >= 0)

    for i in range(n):
        for p in range(P):
            constraints.append(e[i, p] >= 0)
            constraints.append(e[i, p] <= n)

    for i in range(n):
        for p in range(P):
            constraints.append(x[p][i, :] <= 1)
            constraints.append(x[p][i, :] >= 0)

    # ------------------------------------------ COntraintes sur x --------------------------------
    # Constraint 1: An office can only move to at most one other office during a given phase
    for i in range(n):  # i is the office that moves
        for p in range(P):  # p is the phase , n is the number of offices

            constraints.append(cp.sum(x[p][i, :]) <= 1)

    # Constraint 2: An office can only receive at most one other office during a given phase
    for j in range(n):
        for p in range(P):
            constraints.append(cp.sum(x[p][:, j]) <= 1)

    w = []
    for p in range(P):
        w.append(cp.Variable((n, n)))

    # Constraint 3: An office can't move to an office that is already occupied et dont l'occupant ne bouge pas durant la phase
    for i in range(n):
        for j in range(n):
            for p in range(P):
                # constraints.append(x[p][i,j] <= 1-o[j,p-1] * (1 - sum(x[p][j,k]) for k in range(n)))
                # 1 - w ,  1 - uv
                # u = o[j,p-1], v = 1 - sum(x[p][j,k]) for k in range(n)
                constraints.append(w[p][i, j] <= o[j, p - 1])
                constraints.append(w[p][i, j] <= 1 - sum(x[p][j, k] for k in range(n)))
                constraints.append(w[p][i, j] >= o[j, p - 1] - sum(x[p][j, k] for k in range(n)))
                constraints.append(w[p][i, j] >= 0)
                constraints.append(x[p][i, j] <= 1 - w[p][i, j])

    # Constraint 4 : if i == j then x[p][i,j] = 0
    for i in range(n):
        for p in range(1, P):
            constraints.append(x[p][i, i] == 0)

    # Constraint 5 :  Interdire déménagements vers bureaux fermés à chaque phase
    for i in range(n):
        for j in range(n):
            for p in range(P):
                if ferme.get((offices[i], p)) == 1:
                    constraints.append(x[p][j, i] == 0)

    # # Constraint 6 : Tous les bureaux de l'aile qui est fermé doivent déménager
    for i in range(n):
        for p in range(1, P):  # A la phase 0 aucune ail n'est fermée
            if ferme.get((offices[i], p)) == 1:
                constraints.append(cp.sum(x[p][i, :]) >= 1)
                constraints.append(o[i, p] == 0)

    # Constraint 7 : An office can only move when he is occupied at the previous phase
    for i in range(n):
        for p in range(1, P):
            constraints.append(x[p][i, :] <= o[i, p - 1])

    # # ------------------------------------------ COntraintes sur o --------------------------------

    # Constraint 8 : At phase 0 every office is occupied except the office none
    for i in range(n):
        if initial_allocation[offices[i]] == 0:
            constraints.append(o[i, 0] == 0)
        else:
            constraints.append(o[i, 0] == 1)

    # Constraint 9 : when office i receive an office at phase p, then o[i,p] = 1
    for i in range(n):
        for p in range(P):
            for j in range(n):
                constraints.append(o[i, p] >= x[p][j, i])

    # Constraint 10 : if o[i,p-1] == 1 and x[i*n+j,p] == 0 then o[i,p] = 1 (pas de déménagement, donc le bureau reste occupé)

    for i in range(n):
        for p in range(1, P):
            constraints.append(o[i, p] >= o[i, p - 1] - cp.sum(x[p][i, :]))

    # Constraint 11 : The occupation of the office at the end of the last phase depends on the final allocation
    for i in range(n):
        if not final_allocation[offices[i]] == 0:  # If the office is empty we don't add the constraint
            constraints.append(o[i, P - 1] == 1)
        else:
            constraints.append(o[i, P - 1] == 0)

    # Constraint 12 : at each phase, exactly K office are empties ,lier à la contrainte 18
    for p in range(P):
        constraints.append(sum(o[:, p]) == n - K)

    # # ------------------------------------------ COntraintes sur e --------------------------------

    # Constraint 13 : at phase 0 every occupant is in his office except the office none
    for i in range(n):
        if not initial_allocation[offices[i]] == 0:  # If the office is empty we don't add the constraint
            # print("on rentre dans le else pour ", offices[i])
            constraints.append(e[i, 0] == initial_allocation[offices[i]])
        else:
            constraints.append(e[i, 0] == 0)

    # Constraint 14 : The position of the office at the end of the last phase is the same as the first phase, using
    # initial and final allocation
    for i in range(n):
        constraints.append(e[i, P - 1] == final_allocation[offices[i]])

    M = n + 1

    # # Constraint 15 : if the office i moves to office j at phase p then e[j,p] = e[i,p-1],
    # e_ip contains the occupant in office i at phase p
    for i in range(n):
        for j in range(n):
            for p in range(P):
                constraints.append(e[j, p] >= e[i, p - 1] - M * (1 - x[p][i, j]))
                constraints.append(e[j, p] <= e[i, p - 1] + M * (1 - x[p][i, j]))

    # # Constraint 16 : if the occupant in office i don't move at phase p then e[i,p] = e[i,p-1]
    for i in range(n):
        for p in range(1, P):
            constraints.append(e[i, p] >= e[i, p - 1] - M * cp.sum(x[p][i, :]))

    # # Constraint 17 : if o[i,p] = 0 then , e[i,p] = 0, lier avec la contrainte 20

    for i in range(n):
        for p in range(P):
            constraints.append(e[i, p] <= M * o[i, p])

    # # Constraint 25 : The occupants of the Student Association (initially in 'C1')
    # # are never in an office linked to an office containing the occupants of the Presidency ('A1')

    # Add new binary variable q for each phase to implement the constraint 25
    q = []  # q est la multiplication de chaque bureau avec un autre en prenant les valeurs de e
    for p in range(P):
        q.append(cp.Variable((n, n)))

    for p in range(P):
        for i in range(n):
            for j in range(n):
                constraints.append(q[p][i, j] >= 0)
                constraints.append(q[p][i, j] <= 1)

    for p in range(P):
        for office in offices:
            for linked_office in linked_offices[office]:
                constraints.append(q[p][offices.index(office), offices.index(linked_office)]
                                   <= e[offices.index(office), p] / M)
                constraints.append(q[p][offices.index(office), offices.index(linked_office)]
                                   <= e[offices.index(linked_office), p] / M)
                constraints.append(q[p][offices.index(office), offices.index(linked_office)]
                                   >= e[offices.index(office), p] / M + e[offices.index(linked_office), p] / M - 1)

    # ----------------------------------- Regles de MOSEK --------------------------------

    z = cp.Variable(n)
    for i in range(n):
        constraints.append(z[i] >= 0)
        constraints.append(z[i] <= 1)

    # #gap : ]-inf,2] U [4, +inf[
    eps = 1 / M  # On veut les valeurs differentes de 3, or pour modele continue il faut un epsilon, on choisit 1/M
    # pour dire les valeurs inférieur égale à 3-1 =2 et superieur égale à 3+1 = 4, on divise par M car les valeurs
    # sont entre 0 et 1 et divisé par M, # a voir si on veut entre 2.5 et 3.5 et donc on fait 0.5/M
    # Pourquoi 3 ? car on veut que les bureaux A1 et C1 ne soient jamais dans des bureaux liés , c'est à dire 3*1
    interdict_value = []

    for office1 in offices:
        for office2 in offices:
            if office1 in departments['Presidency']:
                if office2 in departments['Students association']:
                    interdict_value.append((offices.index(office2) + 1) * (offices.index(office1) + 1))

    for p in range(1, P):  # A la phase 0 dans l'exemple 2 les bureaux students association et presidency sont à côté
        for office in offices:
            for linked_office in linked_offices[office]:
                for value in interdict_value:
                    constraints.append(q[p][offices.index(office), offices.index(linked_office)]
                                       >= (value + 1) / M - M * (1 - z[offices.index(office)]) + eps)
                    constraints.append(q[p][offices.index(office), offices.index(linked_office)]
                                       <= (value - 1) / M + M * z[offices.index(office)] - eps)

    # Define the objective function
    objective = cp.Minimize(cp.sum(cp.sum(x)) + lambda_ * sum(cp.norm(e[:, p] - e[:, P - 1], 2) ** 2 for p in range(P)))
    # objective = cp.Minimize(cp.sum(cp.sum(x))+ lambda_ * sum(cp.norm(e[:, p] - e[:,0], 2)**2 for p in range(P)))

    # Define and solve the problem
    problem = cp.Problem(objective, constraints)
    # problem.solve(solver = cp.MOSEK,verbose = True)
    problem.solve(verbose=True)

    return x, e.value, o.value, problem


def quadratic_programming_model_continous(offices, phases, ferme, initial_allocation, final_allocation, K,
                                          linked_offices,
                                          departments, lambda_):
    n = len(offices)  # number of offices
    P = len(phases)  # number of phases

    n = n  # nombre de bureaux occupés = 4
    x = []
    for p in range(P):
        x.append(cp.Variable((n, n)))
    e = cp.Variable(
        (n, P))  # e[i][p] is in which office is the occupant initially in office i at phase p
    o = cp.Variable((n, P))  # o[i][p] indicates if office i is occupied at phase p

    # Define the constraints
    constraints = []

    # Constraint 0 : bound the variables
    for i in range(n):
        for p in range(P):
            constraints.append(o[i, p] <= 1)
            constraints.append(o[i, p] >= 0)

    for i in range(n):
        for p in range(P):
            constraints.append(e[i, p] >= 0)
            constraints.append(e[i, p] <= n - 1)

    for i in range(n):
        for p in range(P):
            constraints.append(x[p][i, :] <= 1)
            constraints.append(x[p][i, :] >= 0)

    # ------------------------------------------ COntraintes sur x --------------------------------

    # Constraint 1: An office can only move to at most one other office during a given phase
    for i in range(n):  # i is the office that moves
        for p in range(P):  # p is the phase , n is the number of offices
            constraints.append(cp.sum(x[p][i, :]) <= 1)

    # Constraint 2: An office can only receive at most one other office during a given phase
    for j in range(n):
        for p in range(P):
            constraints.append(cp.sum(x[p][:, j]) <= 1)

    w = []
    for p in range(P):
        w.append(cp.Variable((n, n)))

    # Constraint 3: An office can't move to an office that is already occupied et dont l'occupant ne bouge pas durant la phase
    for i in range(n):
        for j in range(n):
            for p in range(P):
                # constraints.append(x[p][i,j] <= 1-o[j,p-1] * (1 - sum(x[p][j,k]) for k in range(n)))
                # 1 - w ,  1 - uv
                # u = o[j,p-1], v = 1 - sum(x[p][j,k]) for k in range(n)
                constraints.append(w[p][i, j] <= o[j, p - 1])
                constraints.append(w[p][i, j] <= 1 - sum(x[p][j, k] for k in range(n)))
                constraints.append(w[p][i, j] >= o[j, p - 1] - sum(x[p][j, k] for k in range(n)))
                constraints.append(w[p][i, j] >= 0)
                constraints.append(x[p][i, j] <= 1 - w[p][i, j])

    # Constraint 4 : if i == j then x[p][i,j] = 0
    for i in range(n):
        for p in range(1, P):
            constraints.append(x[p][i, i] == 0)

    # Constraint 5 :  Interdire déménagements vers bureaux fermés à chaque phase
    for i in range(n):
        for j in range(n):
            for p in range(P):
                if ferme.get((offices[i], p)) == 1:
                    constraints.append(x[p][j, i] == 0)

    # # Constraint 6 : Tous les bureaux de l'aile qui est fermé doivent déménager
    for i in range(n):
        for p in range(1, P):  # A la phase 0 aucune ail n'est fermée
            if ferme.get((offices[i], p)) == 1:
                constraints.append(cp.sum(x[p][i, :]) >= 1)
                constraints.append(e[i, p] == 0)

    # Constraint 7 : An office can only move when he is occupied at the previous phase
    for i in range(n):
        for p in range(1, P):
            constraints.append(x[p][i, :] <= o[i, p - 1])

    # Constraint 19 : a  chaque phase,la somme de chaque x[i,j] est au moins égale à 1, il y'a forcement 1 deplacement
    for p in range(1, P):
        constraints.append(cp.sum(x[p]) >= 1)

    # # ------------------------------------------ COntraintes sur o --------------------------------

    # Constraint 8 : At phase 0 every office is occupied except the office none
    for i in range(n):
        if initial_allocation[offices[i]] == 0:
            constraints.append(o[i, 0] == 0)
        else:
            constraints.append(o[i, 0] == 1)

    # Constraint 9 : when office i receive an office at phase p, then o[i,p] = 1
    for i in range(n):
        for p in range(P):
            for j in range(n):
                constraints.append(o[i, p] >= x[p][j, i])

    # Constraint 10 : if o[i,p-1] == 1 and x[p][i,j] == 0 then o[i,p] = 1 (pas de déménagement, donc le bureau reste
    # occupé)
    for i in range(n):
        for p in range(1, P):
            constraints.append(o[i, p] >= o[i, p - 1] - cp.sum(x[p][i, :]))

    # Constraint 11: The occupation of the office at the end of the last phase depends on the final allocation
    for i in range(n):
        if not final_allocation[offices[i]] == 0:  # If the office is empty we don't add the constraint
            constraints.append(o[i, P - 1] == 1)
        else:
            constraints.append(o[i, P - 1] == 0)

    # Constraint 12 : at each phase, exactly K office are empties ,lier à la contrainte 18
    for p in range(P):
        constraints.append(sum(o[:, p]) == n - K)

    # # ------------------------------------------ COntraintes sur e --------------------------------

    # Constraint 13: at phase 0 every occupant is in his office except the office none
    for i in range(n):
        if not initial_allocation[offices[i]] == 0:  # If the office is empty we don't add the constraint
            # print("on rentre dans le else pour ", offices[i])
            constraints.append(e[i, 0] == initial_allocation[offices[i]])
        else:
            constraints.append(e[i, 0] == 0)

    # Constraint 14: The position of the office at the end of the last phase is the same as the first phase, using
    # initial and final allocation
    for i in range(n):
        constraints.append(e[i, P - 1] == final_allocation[offices[i]])

    M = n + 1

    # # Constraint 15 : if the office i moves to office j at phase p then e[j,p] = e[i,p-1],
    # e_ip contains the occupant in office i at phase p
    for i in range(n):
        for j in range(n):
            for p in range(P):
                constraints.append(e[j, p] >= e[i, p - 1] - M * (1 - x[p][i, j]))
                constraints.append(e[j, p] <= e[i, p - 1] + M * (1 - x[p][i, j]))

    # # Constraint 16 : if the occupant in office i don't move at phase p then e[i,p] = e[i,p-1]
    for i in range(n):
        for p in range(1, P):
            constraints.append(e[i, p] >= e[i, p - 1] - M * cp.sum(x[p][i, :]))

    # # Constraint 17 : if o[i,p] = 0 then , e[i,p] = 0, lier avec la contrainte 20

    for i in range(n):
        for p in range(P):
            constraints.append(e[i, p] <= M * o[i, p])

    # constraints 19 : la somme des e[i,p] pour chaque phase doit etre égale à 1+2+3+4
    for p in range(1, P):
        constraints.append(sum(e[:, p]) == sum(range(n - K + 1)))

    # Constraint 20 : if e[i,p-1] - j+1 = 0 then x[p][i,j] = 1
    for i in range(n):
        for j in range(n):
            constraints.append(sum(x[P - 1][i, :]) >= cp.abs(e[i, P - 2] - j + 1) / M)

    # # Constraint 25 : The occupants of the Student Association (initially in 'C1')
    # # are never in an office linked to an office containing the occupants of the Presidency ('A1')

    # Add new binary variable q for each phase to implement the constraint 25
    q = []  # q est la multiplication de chaque bureau avec un autre en prenant les valeurs de e
    for p in range(P):
        q.append(cp.Variable((n, n)))

    for p in range(P):
        for i in range(n):
            for j in range(n):
                constraints.append(q[p][i, j] >= 0)
                constraints.append(q[p][i, j] <= 1)

    for p in range(P):
        for office in offices:
            for linked_office in linked_offices[office]:
                constraints.append(q[p][offices.index(office), offices.index(linked_office)]
                                   <= e[offices.index(office), p] / M)
                constraints.append(q[p][offices.index(office), offices.index(linked_office)]
                                   <= e[offices.index(linked_office), p] / M)
                constraints.append(q[p][offices.index(office), offices.index(linked_office)]
                                   >= e[offices.index(office), p] / M + e[offices.index(linked_office), p] / M - 1)

    # ----------------------------------- Regles de MOSEK --------------------------------

    z = cp.Variable(n)
    for i in range(n):
        constraints.append(z[i] >= 0)
        constraints.append(z[i] <= 1)

    # #gap : ]-inf,2] U [4, +inf[
    eps = 1 / M  # On veut les valeurs differentes de 3, or pour modele continue il faut un epsilon, on choisit 1/M
    # pour dire les valeurs inférieur égale à 3-1 =2 et superieur égale à 3+1 = 4, on divise par M car les valeurs
    # sont entre 0 et 1 et divisé par M, # a voir si on veut entre 2.5 et 3.5 et donc on fait 0.5/M
    # Pourquoi 3 ? car on veut que les bureaux A1 et C1 ne soient jamais dans des bureaux liés , c'est à dire 3*1
    interdict_value = []

    for office1 in offices:
        for office2 in offices:
            if office1 in departments['Presidency']:
                if office2 in departments['Students association']:
                    interdict_value.append((offices.index(office2) + 1) * (offices.index(office1) + 1))

    for p in range(1, P):  # A la phase 0 dans l'exemple 2 les bureaux students association et presidency sont à côté
        for office in offices:
            for linked_office in linked_offices[office]:
                for value in interdict_value:
                    constraints.append(q[p][offices.index(office), offices.index(linked_office)]
                                       >= (value + 1) / M - M * (1 - z[offices.index(office)]) + eps)
                    constraints.append(q[p][offices.index(office), offices.index(linked_office)]
                                       <= (value - 1) / M + M * z[offices.index(office)] - eps)

    # ----------------------------------------------------------------------------------------------

    # Define the objective function
    objective = cp.Minimize(cp.sum(cp.sum(x)) + lambda_ * sum(cp.norm(e[:, p] - e[:, P - 1], 2) ** 2 for p in range(P)))
    # objective = cp.Minimize(cp.sum(cp.sum(x))+ lambda_ * sum(cp.norm(e[:, p] - e[:,0], 2)**2 for p in range(P)))

    # Define and solve the problem
    problem = cp.Problem(objective, constraints)
    # problem.solve(solver=cp.MOSEK,verbose = True)
    problem.solve(verbose=True)
    return x, e.value, o.value, problem


def PSD_programming_model(offices, phases, ferme, initial_allocation, final_allocation, K, linked_offices,
                          departments, lambda_):
    n = len(offices)  # number of offices
    P = len(phases)  # number of phases

    n = n  # nombre de bureaux occupés = 4
    x = []
    for p in range(P):
        x.append(cp.Variable((n, n)))
    e = cp.Variable(
        (n, P))  # e[i][p] is in which office is the occupant initially in office i at phase p
    o = cp.Variable((n, P))  # o[i][p] indicates if office i is occupied at phase p

    u = []
    for p in range(P):
        u.append(cp.Variable((n * n)))

    U = []
    for p in range(P):
        U.append(cp.Variable((n * n, n * n), PSD=True))

    # Define the constraints
    constraints = []

    # Contraintes

    for p in range(P):
        constraints.append(U[p] >> 0)
        for i in range(n):
            constraints.append(U[p][i, i] == 1)

    # # u is a vector with the same value of x but is flattened
    for p in range(P):
        for i in range(n):
            for j in range(n):
                constraints.append(u[p][i * n + j] == 2 * x[p][i, j] - 1)

    uu = []
    for p in range(P):
        uu.append(cp.Variable((n * n, n * n)))

    for p in range(P):
        for i in range(n):
            for j in range(n):
                constraints.append(uu[p][i * n + j, j * n + i] <= u[p][i * n + j])
                constraints.append(uu[p][i * n + j, j * n + i] <= u[p].T[i * n + j])
                constraints.append(uu[p][i * n + j, j * n + i] >= u[p][i * n + j] + u[p].T[i * n + j] - 1)

    for p in range(P):
        for i in range(n):
            for j in range(n):
                constraints.append(U[p] >> uu[p])

    # o is bounded between 0 and 1, e is bounded between 0 and n-1
    for i in range(n):
        for p in range(P):
            constraints.append(o[i, p] <= 1)
            constraints.append(o[i, p] >= 0)

    for i in range(n):
        for p in range(P):
            constraints.append(e[i, p] >= 0)
            constraints.append(e[i, p] <= n - 1)

    for i in range(n):
        for p in range(P):
            constraints.append(x[p][i, :] <= 1)
            constraints.append(x[p][i, :] >= 0)

    # ------------------------------------------ COntraintes sur x --------------------------------

    for i in range(n):  # i is the office that moves
        for p in range(P):  # p is the phase , n is the number of offices
            constraints.append(cp.sum(x[p][i, :]) <= 1)

    # Constraint 2: An office can only receive at most one other office during a given phase
    for j in range(n):
        for p in range(P):
            constraints.append(cp.sum(x[p][:, j]) <= 1)

    w = []
    for p in range(P):
        w.append(cp.Variable((n, n)))

    # Constraint 7: An office can't move to an office that is already occupied et dont l'occupant ne bouge pas durant la phase
    for i in range(n):
        for j in range(n):
            for p in range(P):
                # constraints.append(x[p][i,j] <= 1-o[j,p-1] * (1 - sum(x[p][j,k]) for k in range(n)))
                # 1 - w ,  1 - uv
                # u = o[j,p-1], v = 1 - sum(x[p][j,k]) for k in range(n)
                constraints.append(w[p][i, j] <= o[j, p - 1])
                constraints.append(w[p][i, j] <= 1 - sum(x[p][j, k] for k in range(n)))
                constraints.append(w[p][i, j] >= o[j, p - 1] - sum(x[p][j, k] for k in range(n)))
                constraints.append(w[p][i, j] >= 0)
                constraints.append(x[p][i, j] <= 1 - w[p][i, j])

    # Constraint 10 : if i == j then x[p][i,j] = 0
    for i in range(n):
        for p in range(1, P):
            constraints.append(x[p][i, i] == 0)

    # Constraint 11 :  Interdire déménagements vers bureaux fermés à chaque phase
    for i in range(n):
        for j in range(n):
            for p in range(P):
                if ferme.get((offices[i], p)) == 1:
                    constraints.append(x[p][j, i] == 0)

    # # Constraint 13 : Tous les bureaux de l'aile qui est fermé doivent déménager
    for i in range(n):
        for p in range(1, P):  # A la phase 0 aucune ail n'est fermée
            if ferme.get((offices[i], p)) == 1:
                constraints.append(cp.sum(x[p][i, :]) >= 1)
                constraints.append(e[i, p] == 0)

    # Constraint 15 : An office can only move when he is occupied at the previous phase
    for i in range(n):
        for p in range(1, P):
            constraints.append(x[p][i, :] <= o[i, p - 1])

    # Constraint 22 : a  chaque phase,la somme de chaque x[i,j] est au moins égale à 1, il y'a forcement 1 deplacement
    for p in range(1, P):
        constraints.append(cp.sum(x[p]) >= 1)

    # # ------------------------------------------ COntraintes sur o --------------------------------

    # Constraint 3.1: At phase 0 every office is occupied except the office none
    for i in range(n):
        if initial_allocation[offices[i]] == 0:
            constraints.append(o[i, 0] == 0)
        else:
            constraints.append(o[i, 0] == 1)

    # Constraint 4.2 : when office i receive an office at phase p, then o[i,p] = 1
    for i in range(n):
        for p in range(P):
            for j in range(n):
                constraints.append(o[i, p] >= x[p][j, i])

    # Constraint 5 : if o[i,p-1] == 1 and x[p][i,j] == 0 then o[i,p] = 1 (pas de déménagement, donc le bureau reste occupé)

    for i in range(n):
        for p in range(1, P):
            constraints.append(o[i, p] >= o[i, p - 1] - cp.sum(x[p][i, :]))

    # Constraint 3.2: The occupation of the office at the end of the last phase depends on the final allocation
    for i in range(n):
        if not final_allocation[offices[i]] == 0:  # If the office is empty we don't add the constraint
            constraints.append(o[i, P - 1] == 1)
        else:
            constraints.append(o[i, P - 1] == 0)

    # # ------------------------------------------ COntraintes sur e --------------------------------

    # Constraint 0: at phase 0 every occupant is in his office except the office none
    for i in range(n):
        if not initial_allocation[offices[i]] == 0:  # If the office is empty we don't add the constraint
            # print("on rentre dans le else pour ", offices[i])
            constraints.append(e[i, 0] == initial_allocation[offices[i]])
        else:
            constraints.append(e[i, 0] == 0)

    # Constraint 3: The position of the office at the end of the last phase is the same as the first phase, using
    # initial and final allocation
    for i in range(n):
        constraints.append(e[i, P - 1] == final_allocation[offices[i]])

    M = n + 1

    # # Constraint 8 : if the office i moves to office j at phase p then e[j,p] = e[i,p-1],
    # e_ip contains the occupant in office i at phase p
    for i in range(n):
        for j in range(n):
            for p in range(P):
                constraints.append(e[j, p] >= e[i, p - 1] - M * (1 - x[p][i, j]))
                constraints.append(e[j, p] <= e[i, p - 1] + M * (1 - x[p][i, j]))

    # # Constraint 6 : if the occupant in office i don't move at phase p then e[i,p] = e[i,p-1]
    for i in range(n):
        for p in range(1, P):
            constraints.append(e[i, p] >= e[i, p - 1] - M * cp.sum(x[p][i, :]))

    # constraints 26 : la somme des e[i,p] pour chaque phase doit etre égale à 1+2+3+4
    for p in range(1, P):
        constraints.append(sum(e[:, p]) == sum(range(n - K + 1)))
    #
    # Constraint 19 : if e[i,p-1] - j+1 = 0 then x[p][i,j] = 1
    for i in range(n):
        for j in range(n):
            constraints.append(sum(x[P - 1][i, :]) >= cp.abs(e[i, P - 2] - j + 1) / M)

    # # Constraint 25 : The occupants of the Student Association (initially in 'C1')
    # # are never in an office linked to an office containing the occupants of the Presidency ('A1')

    # Add new binary variable q for each phase to implement the constraint 25
    q = []  # q est la multiplication de chaque bureau avec un autre en prenant les valeurs de e
    for p in range(P):
        q.append(cp.Variable((n, n)))

    for p in range(P):
        for i in range(n):
            for j in range(n):
                constraints.append(q[p][i, j] >= 0)
                constraints.append(q[p][i, j] <= 1)

    # Constraint 25 : Pour chaque phase , les bureaux A1 et C1 ne doivent jamais etre dans des bureaux liés

    for p in range(P):
        for office in offices:
            for linked_office in linked_offices[office]:
                constraints.append(q[p][offices.index(office), offices.index(linked_office)]
                                   <= e[offices.index(office), p] / M)
                constraints.append(q[p][offices.index(office), offices.index(linked_office)]
                                   <= e[offices.index(linked_office), p] / M)
                constraints.append(q[p][offices.index(office), offices.index(linked_office)]
                                   >= e[offices.index(office), p] / M + e[offices.index(linked_office), p] / M - 1)

    # ----------------------------------- Regles de MOSEK --------------------------------

    z = cp.Variable(n)
    for i in range(n):
        constraints.append(z[i] >= 0)
        constraints.append(z[i] <= 1)

    # #gap : ]-inf,2] U [4, +inf[
    eps = 1 / M  # On veut les valeurs differentes de 3, or pour modele continue il faut un epsilon, on choisit 1/M
    # pour dire les valeurs inférieur égale à 3-1 =2 et superieur égale à 3+1 = 4, on divise par M car les valeurs
    # sont entre 0 et 1 et divisé par M, # a voir si on veut entre 2.5 et 3.5 et donc on fait 0.5/M
    # Pourquoi 3 ? car on veut que les bureaux A1 et C1 ne soient jamais dans des bureaux liés , c'est à dire 3*1
    interdict_value = []

    for office1 in offices:
        for office2 in offices:
            if office1 in departments['Presidency']:
                if office2 in departments['Students association']:
                    interdict_value.append((offices.index(office2) + 1) * (offices.index(office1) + 1))

    for p in range(1, P):  # A la phase 0 dans l'exemple 2 les bureaux students association et presidency sont à côté
        for office in offices:
            for linked_office in linked_offices[office]:
                # constraints.append(q[p][offices.index(office), offices.index(linked_office)] >= 4/M - M*(1-z) + eps )
                # constraints.append(q[p][offices.index(office), offices.index(linked_office)] <= 2/M + M*z - eps )
                for value in interdict_value:
                    constraints.append(q[p][offices.index(office), offices.index(linked_office)]
                                       >= (value + 1) / M - M * (1 - z[offices.index(office)]) + eps)
                    constraints.append(q[p][offices.index(office), offices.index(linked_office)]
                                       <= (value - 1) / M + M * z[offices.index(office)] - eps)

    # ----------------------------------------------------------------------------------------------

    # Add the new objective to the existing one
    # objective = cp.Minimize(cp.sum(cp.sum(U)))
    objective = cp.Minimize(cp.sum(cp.sum(U)) + lambda_ * sum(cp.norm(e[:, p] - e[:, P - 1], 2) ** 2 for p in range(P)))

    # Define and solve the problem
    problem = cp.Problem(objective, constraints)
    problem.solve(verbose=True)

    return x, e.value, o.value, U, problem


if __name__ == "__main__":

    list_phases = [0, 1, 2, 3, 4, 5]

    example1 = {
        "offices": ['A1', 'B1', 'C1', 'P1', 'N1'],
        "initial_allocation": {
            'A1': 1,  # Presidency
            'B1': 2,  # MIDO
            'C1': 3,  # Students association
            'P1': 4,  # LAMSADE
            'N1': 0  # Vide
        },
        "final_allocation": {
            'A1': 1,  # Presidency
            'B1': 2,  # MIDO
            'C1': 3,  # Students association
            'P1': 4,  # LAMSADE
            'N1': 0  # Vide
        },
        "closed": {
            ("B1", 1): 1,  # B1 fermé phases 1
            ("P1", 2): 1,
            ("C1", 3): 1,
            ("A1", 4): 1
        },
        "K": 1,  # nombre de bureaux vides,
        "departments": {
            'Presidency': ['A1'],
            'MIDO': ['B1'],
            'Students association': ['C1'],
            'LAMSADE': ['P1'],
            'Empty': ['N1']
        },
        "pos": {'N1': (0, 0), 'A1': (0, 1), 'B1': (1, 0), 'P1': (-1, 0), 'C1': (0, -1)},
        # Define positions for each node
        "linked_offices": {
            'A1': ['P1', 'B1'],
            'N1': ['P1', 'B1'],
            'C1': ['P1', 'B1'],
            'P1': ['A1', 'C1'],
            'B1': ['A1', 'C1']
        }
    }

    example2 = {
        "offices": ['A1', 'A2', 'B1', 'B2', 'B3', 'C1', 'C2', 'P1', 'P2', 'P3', 'N1', 'N2', 'N3'],
        "initial_allocation": {
            'P3': 10,
            'A1': 1,
            'A2': 2,
            'B3': 5,
            'P2': 9,
            'N1': 0,
            'N2': 0,
            'N3': 0,
            'B2': 4,
            'P1': 8,
            'C1': 6,
            'C2': 7,
            'B1': 3
        },
        "final_allocation": {
            'P3': 10,
            'A1': 0,
            'A2': 0,
            'B3': 0,
            'P2': 1,
            'N1': 6,
            'N2': 7,
            'N3': 2,
            'B2': 5,
            'P1': 4,
            'C1': 8,
            'C2': 9,
            'B1': 3
        },
        "closed": {
            ("B1", 1): 1,
            ("B2", 1): 1,
            ("B3", 1): 1,
            ("P1", 2): 1,
            ("P2", 2): 1,
            ("P3", 2): 1,
            ("C1", 3): 1,
            ("C2", 3): 1,
            ("A1", 4): 1,
            ("A2", 4): 1
        },
        "K": 3,
        "departments": {
            'Presidency': ['C1', 'C2'],
            'MIDO': ['A2', 'B1', 'B3'],
            'Students association': ['P1', 'P2'],
            'LAMSADE': ['A1', 'P3', 'B2'],
            'Empty': ['N1', 'N2', 'N3']
        },
        "pos": {
            'N1': (0, 0),
            'N2': (0, 1),
            'N3': (0, -1),
            'A1': (-1, 2),
            'A2': (1, 2),
            'B1': (2, 1),
            'B2': (2, 0),
            'B3': (2, -1),
            'C1': (1, -2),
            'C2': (-1, -2),
            'P1': (-2, -1),
            'P2': (-2, 0),
            'P3': (-2, 1)
        },
        "linked_offices": {
            'P3': ['A1', 'P2'],
            'A1': ['A2', 'P3'],
            'A2': ['A1', 'B3'],
            'B3': ['A2', 'B2'],
            'P2': ['P1', 'P3', 'N1'],
            'N1': ['P2', 'N2'],
            'N2': ['N1', 'N3'],
            'N3': ['N2', 'B2'],
            'B2': ['B1', 'B3', 'N3'],
            'P1': ['P2', 'C1'],
            'C1': ['P1', 'C2'],
            'C2': ['C1', 'B1'],
            'B1': ['B2', 'C2']
        }
    }

    examples = [example1, example2]

    # Demander à l'utilisateur de choisir un exemple
    print("Choose an example to use:")
    for i in range(len(examples)):
        print(f"{i + 1}: {examples[i]['offices']}")
    choice = int(input("--> : "))
    example = examples[choice - 1]
    # Demander à l'utilisateur de choisir un programme linéaire
    print("Choose a linear program to use:")
    print("1: Integer linear program")
    print("2: Continuous linear program")
    print("3: Integer linear program with quadratic constraints")
    print("4: Continuous linear program with quadratic constraints")
    print("5: PSD linear program")

    choice = int(input("--> : "))

    if choice == 1:
        x, e, o, P = linear_programming_model(example["offices"], list_phases, example["closed"],
                                              example["initial_allocation"], example["final_allocation"],
                                              example["K"], example["linked_offices"], example["departments"])
    if choice == 2:
        x, e, o, P = linear_programming_model_continous(example["offices"], list_phases, example["closed"],
                                                        example["initial_allocation"], example["final_allocation"],
                                                        example["K"], example["linked_offices"], example["departments"])
    if choice == 3:
        print("Choose a value for lambda")
        lambda_ = float(input("--> : "))
        x, e, o, P = quadratic_programming_model(example["offices"], list_phases, example["closed"],
                                                 example["initial_allocation"], example["final_allocation"],
                                                 example["K"], example["linked_offices"], example["departments"],
                                                 lambda_)
    if choice == 4:
        print("Choose a value for lambda")
        lambda_ = float(input("--> : "))
        x, e, o, P = quadratic_programming_model_continous(example["offices"], list_phases, example["closed"],
                                                           example["initial_allocation"], example["final_allocation"],
                                                           example["K"], example["linked_offices"],
                                                           example["departments"], lambda_)
    if choice == 5:
        print("Choose a value for lambda")
        lambda_ = float(input("--> : "))
        x, e, o, U, P = PSD_programming_model(example["offices"], list_phases, example["closed"],
                                              example["initial_allocation"], example["final_allocation"],
                                              example["K"], example["linked_offices"], example["departments"], lambda_)

    print("x:")
    for p in range(1, len(list_phases)):
        print("Phase ", p, " :\n ", np.round(x[p].value, 2))

    print("\no = ", np.round(o, 2), "\n")
    print("e : ")
    for i in range(len(example["offices"])):
        print(example["offices"][i], ":", (np.round(e[i], 2)), )

    print("\nOptimal value:", P.value, )

    for p in range(len(list_phases)):
        print(f"\nPhase {p}")
        for i in range(len(example["offices"])):
            for j in range(len(example["offices"])):
                if x[p][i, j].value > 0.01:  # On ne considère que les déplacements avec une proba d'au moins 1%
                    office = example["offices"][i]
                    new_office = example["offices"][j]
                    print(f"Office {office} moves to office {new_office} with a probability of {x[p][i, j].value}")

    x_binomial, moves = TraitementMatrix.traitement_matrix(x, example)

    print("\n\nAffichage graphique ?")
    print("1: Oui")
    print("2: Non")
    choice = int(input("--> : "))
    if choice == 1:
        ag = AffichageGraphique.AffichageGraphique(example["offices"], moves, example["departments"], example["pos"])
        ag.display_graph()
    else:
        print("Fin du programme")
        exit(0)
