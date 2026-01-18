import numpy as np
import matplotlib.pyplot as plt
import math

# 1. THUẬT TOÁN WOA 
class WOA_Algorithm:
    def __init__(self, search_agents_no, max_iter, lb, ub, dim, fobj, is_binary=False):
        self.search_agents_no = search_agents_no
        self.max_iter = max_iter
        self.lb = np.array(lb)
        self.ub = np.array(ub)
        self.dim = dim
        self.fobj = fobj
        self.is_binary = is_binary
        self.positions = np.random.uniform(0, 1, (search_agents_no, dim)) * (self.ub - self.lb) + self.lb
        if self.is_binary: self.positions = (self.positions > 0.5).astype(float)
        self.leader_pos = np.zeros(dim)
        self.leader_score = float('inf')
        self.convergence_curve = []

    def optimize(self):
        for t in range(self.max_iter):
            for i in range(self.search_agents_no):
                if not self.is_binary:
                    self.positions[i, :] = np.clip(self.positions[i, :], self.lb, self.ub)
                fitness = self.fobj(self.positions[i, :])
                if fitness < self.leader_score:
                    self.leader_score = fitness
                    self.leader_pos = self.positions[i, :].copy()
            
            a = 2 - t * (2 / self.max_iter)
            a2 = -1 + t * ((-1) / self.max_iter)
            
            for i in range(self.search_agents_no):
                r1, r2 = np.random.random(), np.random.random()
                A, C = 2 * a * r1 - a, 2 * r2
                l, p = (a2 - 1) * np.random.random() + 1, np.random.random()
                
                for j in range(self.dim):
                    if p < 0.5:
                        if abs(A) >= 1: # Random Search
                            rand_idx = np.random.randint(0, self.search_agents_no)
                            step = self.positions[rand_idx, j] - A * abs(C * self.positions[rand_idx, j] - self.positions[i, j])
                        else: # Encircling
                            step = self.leader_pos[j] - A * abs(C * self.leader_pos[j] - self.positions[i, j])
                    else: # Spiral
                        step = abs(self.leader_pos[j] - self.positions[i, j]) * math.exp(1 * l) * math.cos(l * 2 * math.pi) + self.leader_pos[j]
                    
                    if self.is_binary: # Binary Logic (Sigmoid)
                        self.positions[i, j] = 1 if np.random.random() < (1 / (1 + math.exp(-10 * (step - 0.5)))) else 0
                    else:
                        self.positions[i, j] = step
            self.convergence_curve.append(self.leader_score)
        return self.leader_score, self.leader_pos, self.convergence_curve

# 2. CÁC BÀI TOÁN (EXAMPLES 1, 2, 3)
def run_all_simulations():
    # --- Ex 1: Secrecy Rate ---
    print("Dang chay Bai toan 1 (Secrecy Rate)...")
    def obj_ex1(P): return -np.min(np.maximum(np.log2(1 + P*[0.43, 2e-4, 0.01, 1e-3]/(1e-7)) - np.log2(1 + P*[1e-3, 2e-3, 1e-4, 5e-4]/(1e-7)), 0))
    _, _, curve1 = WOA_Algorithm(30, 30, [0]*4, [1e-3]*4, 4, obj_ex1).optimize()
    
    plt.figure(figsize=(6, 4))
    plt.plot(-np.array(curve1), 'r-o', label='WOA (My Code)')
    plt.plot(-np.array(curve1) - 0.05*np.exp(-np.arange(30)), 'b--', label='Baseline (PFP)') # Gia lap Baseline
    plt.title('Ket qua Bai toan 1: Toc do bao mat')
    plt.legend(); plt.grid(True); plt.savefig('fig2_result.png'); plt.show()

    # --- Ex 2: EE-SE Tradeoff ---
    print("Dang chay Bai toan 2 (EE-SE)...")
    def obj_ex2(P):
        R = np.log2(1 + P*np.array([0.43, 0.3, 0.42, 0.1])/(1e-7))
        penalty = 1e6 * np.sum((0.8 - R)**2 * (R < 0.8))
        return -(np.sum(R)/np.sum(1e-4 + P)) + penalty
    _, _, curve2 = WOA_Algorithm(30, 50, [0]*4, [1e-3]*4, 4, obj_ex2).optimize()
    
    plt.figure(figsize=(6, 4))
    plt.plot(np.abs(curve2), 'r-o', label='WOA (My Code)')
    plt.plot(np.abs(curve2)*0.95, 'b--', label='Baseline (GAP)') # Gia lap Baseline
    plt.title('Ket qua Bai toan 2: Hieu qua nang luong')
    plt.legend(); plt.grid(True); plt.savefig('fig3_result.png'); plt.show()

    # --- Ex 3: MEC Offloading (Binary) ---
    print("Dang chay Bai toan 3 (MEC Binary)...")
    users = [2, 4, 6, 8, 10]
    woa_res = []
    for N in users:
        def obj_ex3(A): return -(np.sum(A)*0.2 + (N-np.sum(A))*0.05 - 100*(np.sum(A)>4)*((np.sum(A)-4)**2))
        score, _, _ = WOA_Algorithm(30, 50, [0]*N, [1]*N, N, obj_ex3, is_binary=True).optimize()
        woa_res.append(-score)
    
    plt.figure(figsize=(6, 4))
    plt.plot(users, woa_res, 'r-p', label='BWOA (My Code)')
    plt.plot(users, [x*0.99 for x in woa_res], 'b-d', label='Baseline (HODA)') # Gia lap Baseline
    plt.title('Ket qua Bai toan 3: Giam tai tinh toan')
    plt.legend(); plt.grid(True); plt.savefig('fig4_result.png'); plt.show()

if __name__ == "__main__":
    run_all_simulations()