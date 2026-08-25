import numpy as np
import scqubits as scq
import qutip as qt
from scqubits.utils.cpu_switch import get_map_method
from numpy.linalg import matrix_power
import time
import os
import sys
from datetime import datetime
import scipy as sp
from scipy.optimize import linear_sum_assignment
from scipy.optimize import minimize
from scqubits import Transmon
import datetime

try:
    import psutil
except ImportError:
    psutil = None
    
# import resource

hbar = sp.constants.hbar
q = sp.constants.elementary_charge

def tidy(M,tol =1e-8):
    '''gets rid of small elements and returns the sparse version'''
    M[abs(M)<tol]=0
    return M

def find_transmon_parameters(target_f01, target_alpha, ng=0.0, max_iter=200):
    """
    Given a target f01 (GHz) and anharmonicity alpha (GHz), 
    find EJ and EC that produce a transmon with those properties.
    Returns: EJ, EC in GHz
    """
    def cost(params):
        EJ, EC = params
        if EJ <= 0 or EC <= 0:
            return 1e8  # Penalize nonphysical values

        transmon = Transmon(EJ=EJ, EC=EC, ng=ng, ncut=100)
        evals = transmon.eigenvals()   

        f01 = evals[1] - evals[0]
        f12 = evals[2] - evals[1]
        alpha = f12 - f01

        return (f01 - target_f01)**2 + ((alpha - target_alpha)*100)**2

    # Initial guess using rough analytical estimates
    EC_guess = -target_alpha
    EJ_guess = (target_f01 + EC_guess)**2 / (8 * EC_guess)
    initial_guess = [EJ_guess, EC_guess]

    bounds = [(0.1 , 1000), (0.003 , 2 )] # Reasonable bounds in GHz

    result = minimize(cost,initial_guess, bounds=bounds, method='L-BFGS-B', options = {'maxiter': 500, 'ftol': 1e-15, 'gtol': 1e-12 } )

    if result.success:
        EJ_opt, EC_opt = result.x
        return EJ_opt, EC_opt
    else:
        #raise RuntimeError("Optimization failed: " + result.message)
        print("optimization failed")
        return EJ_guess, EC_guess
        
def safe_eigenstates(H: qt.Qobj):
    """
    Return eigenvalues and eigenstates of a Qobj.
    If H is diagonal, skip eigensolver and build directly.
    """
    # Check if diagonal: off-diagonal entries must all be zero
    ar = H.full()
    is_diagonal = np.array_equal(ar, np.diag(np.diag(ar)))

    if is_diagonal:
        diag_entries = np.array(H.diag())
        N = H.shape[0]
        evecs = [qt.basis(N, i) for i in range(N)]
        return [diag_entries, evecs]
    else:
        return H.eigenstates()  
    
def max_overlap_idx_simple(old_states, new_states):
    #old_states = array of old states
    #new_states = array of new states
    # return an array of length len(new_states)
    #ans[i] =  index of state in old_states that has the max overlap with new_states[i]
    ans = np.zeros(len(new_states))
    for i in range(len(ans)):
        ans[i] = np.argmax([np.absolute(new_states[i].overlap(old_states[j]))**2 for j in range(len(old_states))])
    return ans



def max_overlap_idx(old_states, new_states):
    # Construct the cost matrix: shape (len(new_states), len(old_states))
    cost_matrix = np.zeros((len(new_states), len(old_states)))

    for i in range(len(new_states)):
        for j in range(len(old_states)):
            cost_matrix[i, j] = -np.abs(new_states[i].overlap(old_states[j]))**2  # Negative for maximization

    # Hungarian algorithm to minimize cost (i.e., maximize overlap)
    row_ind, col_ind = linear_sum_assignment(cost_matrix)
    
    # `col_ind` gives the matched old_state for each new_state[row_ind]
    result = np.zeros(len(new_states), dtype=int)
    result[row_ind] = col_ind
    return result
    
def average_n(undriven_estates, new_states):
    #undriven_estates = undriven eigenstates
    #return an array of length len(new_states) with average number of photons
    ans = np.zeros(len(new_states))
    for i in range(len(ans)): 
        ans[i] = np.sum([(np.absolute(new_states[i].overlap(undriven_estates[j]))**2)*j for j in range(len(undriven_estates))])
    return ans
    
    
def assign_branch(max_ove_m):
    #len(max_ove_m) = len(epsilon_vals)
    #max_ove_m[i] = max_overlap_idx(floquet_modes[i], floquet_modes[i+1])
    #ans[i][j] = branch number of jth floquest state for epsilon = epsilon_vals[i]
    ans = np.zeros((len(max_ove_m), len(max_ove_m[0])))
    ans[0][:] = max_ove_m[0][:]
    for i in range(1, len(ans)):
        for j in range(len(ans[i])):
            new = ans[i-1][int(max_ove_m[i][j])]
            ans[i][j] = new
    return ans
    
def resort_arr_by_branch(arr, branch_assign):
    #arr.shape == (len(epsilon_vals), dim) == branch_assign)
    if (arr.shape)[:2] == (branch_assign.shape)[:2]:
        new = np.zeros_like(arr)
        for i in range(arr.shape[0]):
            for j in range(arr.shape[1]):
                new[i][int(branch_assign[i][j])] = arr[i][j]
    else:
        print("(arr.shape)[:2] == (branch_assign.shape)[:2] not satiefied")
        new = 0
    return new    
    
def actual_energies(undriven_ergs, q_ergs, freq_d):
    # undriven_ergs.shape = dim eigen energies of undriven eigen states
    # q_ergs.shape = (epsilon_vals, dim) branch-sorted quasi energies
    # drive frequency
    # !!keep everything in same units
    new = np.zeros_like(q_ergs)
    for branch_idx in range(len(undriven_ergs)):
        zone_num = np.round(undriven_ergs[branch_idx]/freq_d)
        #zone_num = np.round((undriven_ergs[branch_idx]-q_ergs[0][branch_idx])/freq_d)
        for eps_idx in range((q_ergs.shape)[0]):
            new[eps_idx][branch_idx] =  zone_num*freq_d + q_ergs[eps_idx][branch_idx]
            if eps_idx != ((q_ergs.shape)[0]-1):
                jump = q_ergs[eps_idx][branch_idx] - q_ergs[eps_idx+1][branch_idx]
                if np.abs(jump)> freq_d/2:
                    zone_num = zone_num + np.sign(jump)
    return new
    

    
def eps_to_eta(w_d, w_s, eps, n_zpf):
    return np.absolute(w_d*eps/(w_d**2 - w_s**2))*n_zpf
    
def eta_to_eps(w_d, w_s, eta, n_zpf):
    return np.absolute(eta*(w_d**2 - w_s**2)/(w_d))/n_zpf

def get_floquet_overlaps(Ham, charge_op, epsilon_vals, omega_d, save_data = False, filename = None):
    print("inside _get_floquet_overlaps()")
    args = {'w': omega_d}
    T = np.real(2 * np.pi / omega_d)

    H0_Lab = Ham
    dim =  Ham.shape[0]
    # note undriven eigenstates, initial state is the ground state 
    undriven_estates = H0_Lab.eigenstates()
    
    f_ergs = np.zeros((len(epsilon_vals), dim))
    max_ove_m = np.zeros((len(epsilon_vals), dim))
    max_ove_m0 = np.zeros((len(epsilon_vals), dim))
    avg_n = np.zeros((len(epsilon_vals), dim))
    floquet_modes = []

    old_states= undriven_estates[1]

    for eps_idx, eps_val in enumerate(epsilon_vals):
        # print(fr"Solving for $\omega_d$ = {omega_d}, epsilon = {eps_val} ({eps_idx}/{len(epsilon_vals)})", flush = True)
        # Adds the drive term to the Hamiltonian
        H1 = eps_val * charge_op
        H = [H0_Lab, [H1, 'sin(w*t)']]
        
        # Finds the floquet modes and quasienergies
        fb = qt.FloquetBasis(H, T, args=args,options= {'nsteps': 10000, 'rtol': 1e-6, 'atol': 1e-8 })
        f_modes_0 = fb.mode(0)
        f_energies = fb.e_quasi
        
        floquet_modes.append(f_modes_0)
        f_ergs[eps_idx] = f_energies
        avg_n[eps_idx][:] = average_n(undriven_estates[1], f_modes_0)

        # branch analysis
        max_ove_m[eps_idx][:] = max_overlap_idx(old_states, f_modes_0)  # this way, the next amplitude step in a branch is the state that has max overlap with the previous state 
        # max_ove_m0[eps_idx][:] = max_overlap_idx(undriven_estates[1], f_modes_0)  # this way, the next state in the branch is the state that has max overlap with the correspondng undriven state
        old_states = f_modes_0
    #resort the modes according to their branches
    branch_assign_0  = assign_branch(max_ove_m)  
    f_ergs = resort_arr_by_branch(f_ergs, branch_assign_0)
    avg_n = resort_arr_by_branch(avg_n, branch_assign_0)
    floquet_modes = np.array(floquet_modes)
    floquet_modes = resort_arr_by_branch(floquet_modes, branch_assign_0)

    if save_data: 
        if filename ==None:
            filename = f"Floquet_data_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.npz"
        np.savez(filename,  f_ergs = f_ergs, floquet_modes = floquet_modes, Ham = Ham, charge_op= charge_op, 
                    epsilon_vals = epsilon_vals, omega_d =omega_d)
        print("Data saved. filename: ",filename)

    return f_ergs,  floquet_modes, avg_n 
    # f_ergs = quasi energy of #dim floquet modes for each epsilon
    #max_ove_m = see definition
    #floquet_modes = dim number of dim-dimensional floquet modes for each epsilon
    

def mem_report(tag):
    """Report memory usage and limits for this process."""
    pid = os.getpid()
    msg = [f"[{tag}] pid={pid}"]

    if psutil:
        proc = psutil.Process(pid)
        mem = proc.memory_info()
        msg.append(f"RSS={mem.rss/1e6:.1f} MB, VMS={mem.vms/1e6:.1f} MB")

    # resource limits (soft, hard)
    soft, hard = resource.getrlimit(resource.RLIMIT_AS)
    if soft == resource.RLIM_INFINITY:
        msg.append("Address space limit: unlimited")
    else:
        msg.append(f"Address space limit: {soft/1e6:.1f} MB")

    # cgroup check (if exists, typical in Slurm/containers)
    cg_mem_file = "/sys/fs/cgroup/memory.max"
    if os.path.exists(cg_mem_file):
        try:
            with open(cg_mem_file) as f:
                limit = int(f.read().strip())
            if limit < 1 << 60:  # ignore "max" placeholder
                msg.append(f"cgroup memory.max = {limit/1e6:.1f} MB")
        except Exception:
            pass

    print(" | ".join(msg), flush=True)

def debug_get_floquet_overlaps_Tmon(param_tuple):
    omega_d, ng, EJ_1, EJ_2, EJ_3, EJ_4, EC, dim, epsilon_vals = param_tuple
    print(f"--> Worker started with dim={param_tuple[7]}", flush=True)
    print("inside _get_floquet_overlaps()")    
    
    if psutil:
        proc = psutil.Process(os.getpid())
        print(f"Worker memory: {proc.memory_info().rss/1e6:.1f} MB", flush=True)
    mem_report(f"started Worker dim={param_tuple[7]}")
    
    args = {'w': omega_d}
    T = np.real(2 * np.pi / omega_d)

    # Sets the new offset charge and gets the new Hamiltonian and charge operator
    tmon = scq.Transmon(EJ=EJ_1, EC=EC, ng=ng, ncut=dim*2, truncated_dim=dim)
    H_tmon_op = tmon.hamiltonian()
    print("generated tmon", flush= True)
    
    exp_i_phi = tmon.exp_i_phi_operator() #exp(i*phi)
    cos2_op = (matrix_power(exp_i_phi, 2) + matrix_power(exp_i_phi.T, 2))/2   #cos(2*phi)
    cos3_op = (matrix_power(exp_i_phi, 3) + matrix_power(exp_i_phi.T, 3))/2   #cos(3*phi)
    cos4_op = (matrix_power(exp_i_phi, 4) + matrix_power(exp_i_phi.T, 4))/2   #cos(4*phi)
    H_tmon_op -= EJ_2*cos2_op
    H_tmon_op -= EJ_3*cos3_op
    H_tmon_op -= EJ_4*cos4_op

    H0_Lab = scq.identity_wrap(H_tmon_op, tmon, [tmon])
    n_tmon_op = tmon.n_operator()
    n_tmon = scq.identity_wrap(n_tmon_op, tmon, [tmon])
    charge_op = n_tmon
     
    # note undriven eigenstates, initial state is the ground state of the SNAIL
    print("about to generate eigen states", flush= True)
    tmon_estates = H0_Lab.eigenstates()
    psi0 =  tmon_estates[1][0]
    actual_freq = np.real(tmon_estates[0][1] -  tmon_estates[0][0])/(2*np.pi)
    actual_alpha = np.real(tmon_estates[0][2] -  tmon_estates[0][1])/(2*np.pi) - actual_freq
    
    overlaps = np.zeros((len(epsilon_vals), dim))
    f_ergs = np.zeros((len(epsilon_vals), dim))
    max_ove_m = np.zeros((len(epsilon_vals), dim))
    avg_n = np.zeros((len(epsilon_vals), dim))
    old_states= tmon_estates[1]
    # Floquet decomposition
    for eps_idx, eps_val in enumerate(epsilon_vals):
        print(fr"Solving for $\omega_d/omega/t$ = {omega_d/(2*np.pi*actual_freq)} ng = {ng} epsilon = {eps_val} ({eps_idx}/{len(epsilon_vals)})", flush = True)
        # Adds the drive term to the Hamiltonian
        H1 = eps_val * charge_op
        H = [H0_Lab, [H1, 'sin(w*t)']]
        
        # Finds the floquet modes and quasienergies
        fb = qt.FloquetBasis(H, T, args=args,options= {'nsteps': 100000})
        f_modes_0 = fb.mode(0)
        f_energies = fb.e_quasi
        
        # Decomposes the initial state in the Floquet basis
        f_coeff = fb.to_floquet_basis(psi0)
        # overlap of psi0 with floquet modes, not sorted
        overlaps[eps_idx] =  (np.abs(f_coeff[:]**2)[:,0])
        f_ergs[eps_idx] = f_energies
        
        max_ove_m[eps_idx][:] = max_overlap_idx(old_states, f_modes_0)
        avg_n[eps_idx][:] = average_n(tmon_estates[1], f_modes_0)
        old_states = f_modes_0
        if eps_idx == 0:
            first_states = f_modes_0
    
    max_drive = 0    
    for eps_idx, eps_val in enumerate(epsilon_vals):
        # Find the maximum drive strength for which the sum of the overlap in the two largest eigenstates is greater than 0.5
        sorted_overlaps = np.sort(overlaps[eps_idx])[::-1]        
        if sorted_overlaps[0]+sorted_overlaps[1] > 0.5:
            max_drive = eps_val
        else:
            break
    
    mem_report(f"Worker dim={param_tuple[7]}")
    return overlaps, max_drive, f_ergs,  max_ove_m, f_modes_0, avg_n ,actual_freq, actual_alpha, first_states

    #overlaps = overlap of psi0 with floquet modes for each epsilon
    #maxdrive = max apsilon for each omega_d
    # f_ergs = quasi energy of #dim floquet modes for each epsilon
    #max_ove_mm = see definition
    #f_mode_0 =  only last set of floquet modes is returned in case we have to fuse 2 ranges of epsilon_vals
    #

