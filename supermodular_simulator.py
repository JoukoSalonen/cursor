import numpy as np
from itertools import product

# === Toy Model Parameters ===
# Strategies: 0=Low, 1=Med, 2=High (for a combined action across phases, or you can expand later)
STRATS = [0, 1, 2]
N = len(STRATS)

# Payoff function for player i
# u = creation_return + capture_profit - cost + devolution_term (supermodular)
def payoff(own, other, 
           alpha_create=2.0, beta_capture=1.5, 
           gamma_dev=3.0, delta_supermod=2.0):
    # Simplified: higher action = more creation + capture potential
    create = alpha_create * own
    capture = beta_capture * own * 0.8  # diminishing returns on pure capture
    # Devolution phase with supermodularity
    dev_base = gamma_dev * own
    supermodular = delta_supermod * own * other   # <-- KEY for abundance/complementarities
    return create + capture + dev_base + supermodular

# Build payoff matrices (A for player 1, B for player 2)
A = np.zeros((N, N))
B = np.zeros((N, N))
for i, s1 in enumerate(STRATS):
    for j, s2 in enumerate(STRATS):
        A[i, j] = payoff(s1, s2)
        B[i, j] = payoff(s2, s1)  # symmetric for simplicity

print("Payoff matrix for Player 1 (A):\n", A)
print("\nPayoff matrix for Player 2 (B):\n", B)

# === Iterated Best Response (guaranteed to converge in supermodular games) ===
def best_response(player_payoff, opponent_strat_idx):
    payoffs = [player_payoff[s, opponent_strat_idx] for s in range(N)]
    return np.argmax(payoffs)

def iterated_best_response(max_iter=50):
    # Start from lowest equilibrium candidate
    s1, s2 = 0, 0
    history = [(s1, s2)]
    
    for _ in range(max_iter):
        new_s1 = best_response(A, s2)
        new_s2 = best_response(B, new_s1)
        if (new_s1, new_s2) == (s1, s2):
            break
        s1, s2 = new_s1, new_s2
        history.append((s1, s2))
    
    return history[-1], history  # final eq + path

eq_low, path_low = iterated_best_response()
print(f"\nEquilibrium from low start: Player1={STRATS[eq_low[0]]}, Player2={STRATS[eq_low[1]]}")

# Try from high start to find other equilibrium (lattice property)
def iterated_best_response_high(max_iter=50):
    s1, s2 = 2, 2
    for _ in range(max_iter):
        new_s1 = best_response(A, s2)
        new_s2 = best_response(B, new_s1)
        if (new_s1, new_s2) == (s1, s2):
            break
        s1, s2 = new_s1, new_s2
    return (s1, s2)

eq_high = iterated_best_response_high()
print(f"Equilibrium from high start: Player1={STRATS[eq_high[0]]}, Player2={STRATS[eq_high[1]]}")

# Compute "abundance" metric (total devolved value proxy)
def abundance(eq):
    s1, s2 = eq
    return payoff(STRATS[s1], STRATS[s2]) + payoff(STRATS[s2], STRATS[s1])

print(f"\nAbundance at low eq: {abundance(eq_low):.2f}")
print(f"Abundance at high eq: {abundance(eq_high):.2f}")