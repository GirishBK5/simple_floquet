import numpy as np
import math
import scqubits as scq
import itertools
import qutip as qt
from scqubits.utils.cpu_switch import get_map_method
from numpy.linalg import matrix_power
import time
import os
import sys
from datetime import datetime
from tqdm import tqdm
from matplotlib.widgets import Slider
import ipywidgets as widgets
from ipywidgets import interact, Output, fixed
import scipy as sp
from scqubits import Transmon


    

# import SNAIL_func
# from SNAIL_func import *
from misc_func import tidy
hbar = sp.constants.hbar
q = sp.constants.elementary_charge

def H_sn_charge(params):
    #SNAIL HAmiltonian using the weird n/3 operator 

    alpha, LJ_L, ng, n, m, SCap, phi_ext, dim = params
    L_lin = 0

    #classical
    snail = SNAIL(Ljl=LJ_L, alpha=alpha, n=n, m=m, Llin=L_lin, cap= SCap)
    snail.solveForNullPoint()
    
    if phi_ext == None:
        phi_ext = snail.nullFlux                       #fixed by g_4 = 0, flux through every individual loop
        
    phi_min = snail.getPhiMin(phi_ext)                    #fixed by phi_ext, phi_min/m across individual loop
    # snail.cap = 1/((s_omega_w**2)*(snail.L_null+L_lin))      #[Farad] fixed by omega_s
    # snail.f_null = 1 / np.sqrt((snail.L_null + snail.Llin) * snail.cap)*1/(2*np.pi)
    snail.Modulation()
    s_cap = snail.cap 

    #charge basis Hamiltonian
    if dim == None:
        dim = int(np.max([50, 2*(snail.S_pot(phi_min+m*n*np.pi, phi_ext) - snail.S_pot(phi_min, phi_ext))/(snail.freq(phi_ext)*2*np.pi*hbar) ]))

    exp_iphi_over3 = qt.qdiags(np.ones(4*dim), offsets=[-1], dims = (4*dim+1, 4*dim+1))
    cos_phi_over3 = (exp_iphi_over3 +exp_iphi_over3.dag())/2
    sin_phi_over3 = (exp_iphi_over3 -exp_iphi_over3.dag())/2j
    cos_phi = (exp_iphi_over3**3 +exp_iphi_over3.dag()**3)/2
    sin_phi = (exp_iphi_over3**3 -exp_iphi_over3.dag()**3)/2j
    n_over3 = qt.charge(2*dim,-2*dim)/3
    
    EJ_L = (hbar/(2*q))**2 * 1/LJ_L * 1/hbar * 1/(2*np.pi) *1e-9  #frequency units GHz # n large junctions
    EC = q**2/(2*s_cap) * 1/hbar * 1/(2*np.pi) *1e-9
    
    print(f"EJ_L = {EJ_L} GHz, EJ_S = {alpha*EJ_L} GHz, EC = {EC} GHz, alpha = {alpha}")
    H_sn_charge = 4*EC*(n_over3 - ng)**2 -3*EJ_L*np.cos(phi_ext/3)*cos_phi_over3 + 3*EJ_L*np.sin(phi_ext/3)*sin_phi_over3 -alpha*EJ_L*cos_phi
    print(f"Lowest eigenenergies = {(H_sn_charge.eigenstates()[0]- H_sn_charge.eigenstates()[0][0])[:5]}")

    return H_sn_charge  # frequency units
    
def H_sn_ladder(params):
    #SNAIL hamiltonian using ladder operator
    # return Hamiltonian and charge operator in energy eigenbasis
    
    alpha, LJ_L, ng, n, m, SCap, phi_ext, dim = params
    #classical
    snail = SNAIL(Ljl=LJ_L, alpha=alpha, n=n, m=m, Llin=0, cap= SCap)
    snail.solveForNullPoint()
    
    if phi_ext == None:
        phi_ext = snail.nullFlux                       #fixed by g_4 = 0, flux through every individual loop
        
    phi_min = snail.getPhiMin(phi_ext)                    #fixed by phi_ext, phi_min/m across individual loop
    snail.Modulation()
    s_cap = snail.cap 

    #charge basis Hamiltonian    #dim = 2 times number of states in the well
    if dim == None:
        dim = int(np.max([50, 2*(snail.S_pot(phi_min+m*n*np.pi, phi_ext) - snail.S_pot(phi_min, phi_ext))/(snail.freq(phi_ext)*2*np.pi*hbar) ]))
        
    n_cut = int(np.max([100, 2*dim ]))
    s_de = qt.destroy(n_cut)
    
    phi_zpf = np.sqrt(hbar / 2 * np.sqrt(snail.L_null / snail.cap)) / phi0
    s_num = -1j*(s_de - s_de.dag())/(2*phi_zpf) #charge operator
    s_phi = phi_zpf*(s_de+s_de.dag())       #phase operator
                
    # Gets the SNAIL Hamiltonian in s.dag*s basis
    Hc = ((s_num - ng*qt.qeye(dim))**2)*4*(q**2/hbar)/(2*snail.cap) 
    Hj = -alpha*snail.EjL*m*(1/hbar)*((s_phi*(1/m) + phi_min*qt.qeye(dim)*(1/m)).cosm()) - n*m*snail.EjL*(1/hbar)*((((phi_ext-phi_min*(1/m))*qt.qeye(dim)-s_phi*(1/m))/n).cosm())
    H_snail =  (Hc+Hj) * 1/(2*np.pi) *1e-9      # in frequency units                                                                                                                                              
    
    [D,V] = np.linalg.eigh(H_snail.full())
    # Substract the ground energy from all energies so that E_{0_t} = 0:
    #D -= D[0]
    trunc_V = V[:,0:dim]
    trunc_charge_op = np.conj(trunc_V).T@(s_num.full())@trunc_V
    
    return qt.Qobj(tidy(np.diag(D[:dim]))) , qt.Qobj(tidy(trunc_charge_op))

    
def H_jaTmon_ladder(params):
    EJ, EC, n, dim, ng = params
    
    if dim == None:
        dim = int(np.max([50, 2*n*EJ/(np.sqrt(8*EJ*EC/n) - EC/(n**2))]))
    
    n_cut = int(np.max([100, 2*dim ]))
    q_de = qt.destroy(n_cut)
    phi_zpf =np.power(2*n*EC/EJ, 1/4)
    
    q_phi = phi_zpf*(q_de + q_de.dag())
    q_num = -1j*(q_de - q_de.dag())/(2*phi_zpf)
    charge_op = q_num
    
    # Gets the SNAIL Hamiltonian in s.dag*s basis
    Hc = ((q_num - ng*qt.qeye(dim))**2)*4*EC
    Hj = -n*EJ*((q_phi*1/n).cosm())
    H_ja = Hc + Hj
    
    [D,V] = np.linalg.eigh(H_ja.full())
    # Substract the ground energy from all energies so that E_{0_t} = 0:
    #D -= D[0]
    trunc_V = V[:,0:dim]
    trunc_charge_op = np.conj(trunc_V).T@(charge_op.full())@trunc_V
    trunc_phi_op = np.conj(trunc_V).T@(q_phi.full())@trunc_V
    
    return qt.Qobj(tidy(np.diag(D[:dim]))) , qt.Qobj(tidy(trunc_charge_op)) , qt.Qobj(tidy(trunc_phi_op))                                                                                                                                                                        
    

def H_Tmon_scq_higher_harmonics(EJ_list,EC,dim,ng=0.0,max_charge=200):
    """
    Including m_max harmonics of the Josephson harmonics, returns the transmon Hamiltonian and charge operator in the transmon energy basis. Gate charge offset is included in both.
    
    Parameters
    ----------
    EJ_list: list of floats
        List of Josephson energy values E_{J.m} for all the harmonics in the Josephson energy,  sum_m E_{J,m} cos(m varphi)
    EC: float
        Charging energy.
    dim : int,
        Dimension of the truncated energy basis.
    ng : int, default 0.0
        Gate charge offset.
    max_charge : int , default: 200
        Maximum charge state. This is, the charge operator is $\hat {n} = \sum_{n=-dim_charge}^{dim_charge} n \ket{n}\bra{n}.
    
    """
    # Check that EJ_list is a list:
    if not isinstance(EJ_list, list):
        raise TypeError(f"list expected for EJ_list, got '{type(EJ_list).__name__}'")
        
    tmon = scq.Transmon(EJ=EJ_list[0], EC=EC, ng=ng, ncut=max_charge, truncated_dim=2*dim)
    H_tmon_op = tmon.hamiltonian()
    
    exp_i_phi = tmon.exp_i_phi_operator() #exp(i*phi)
    for ej_idx in range(1, len(EJ_list)):
        cosn_op = (matrix_power(exp_i_phi, ej_idx+1) + matrix_power(exp_i_phi.T, ej_idx+1))/2   #cos(2*phi)
        H_tmon_op -= EJ_list[ej_idx]*cosn_op

    #H0_Lab = scq.identity_wrap(H_tmon_op, tmon, [tmon])
    H0_Lab = qt.Qobj(H_tmon_op)
    n_tmon_op = tmon.n_operator()
    #n_tmon = scq.identity_wrap(n_tmon_op, tmon, [tmon])
    n_tmon = qt.Qobj(n_tmon_op)
    charge_op = n_tmon
    
    [D,V] = np.linalg.eigh(H0_Lab.full())
    # Substract the ground energy from all energies so that E_{0_t} = 0:
    #D -= D[0]
    trunc_V = V[:,0:dim]
    trunc_charge_op = np.conj(trunc_V).T@(charge_op.full())@trunc_V
    
    return qt.Qobj(tidy(np.diag(D[:dim]))) , qt.Qobj(tidy(trunc_charge_op))    
    
    
def H_n2JA_tmon_scq(EJ, EC, dim, cutoff = [150,150], ng= [0.0 , 0.0]):
    
    ja_yaml = """
    branches:
    - [JJ, 0, 1, EJ_L = 233.51, EC_JL=0.3966]
    - [JJ, 1, 2, EJ_L, EC_JL]
    - [C, 0, 2, EC = 0.02948]
    """
    
    ja_circ = scq.Circuit(ja_yaml, from_file=False, use_dynamic_flux_grouping=False, generate_noise_methods=False)
        
    ja_circ.cutoff_n_1 = cutoff[0]
    ja_circ.cutoff_n_2 = cutoff[1]
    ja_circ.ng1 = ng[0]
    ja_circ.ng2 = ng[1]

    ja_circ.EJ_L = EJ
    ja_circ.EC_JL = 92.62/ja_circ.EJ_L
    ja_circ.EC = EC
    
    # ja_circ.hamiltonian() already gives sparse CSC
    H0_Lab = ja_circ.hamiltonian()

    # Compute lowest k eigenpairs
    [D,V] = np.linalg.eigh(H0_Lab)
    # Sort them
    idx = np.argsort(D)
    D = D[idx]
    V = V[:, idx]
    # Eigenvectors truncated
    trunc_V = V[:,0:dim]
    # Truncated Hamiltonian in diagonal form
    H_ja = qt.Qobj(np.diag(D[0:dim]))


    #charge operator
    n1_op = ja_circ.get_operator_by_name('n1')
    # Project into eigenbasis
    n1_trunc = trunc_V.conj().T @ (n1_op.full()) @ trunc_V   # shape (dim, dim)
    
    return H_ja , qt.Qobj(tidy(n1_trunc))
    
def H_ja_1mode_charge(EJ , EC, n = 2, dim = 50, ng = 0, cutoff = 200):
    #phi_over_n = phi_d
    #nN = N_d
    nN = qt.charge(cutoff,-cutoff) 
    
    exp_iphi_over_n = qt.qdiags(np.ones(2*cutoff), offsets=[+1], dims = (2*cutoff+1, 2*cutoff+1))
    cos_phi_over_n = (exp_iphi_over_n +exp_iphi_over_n.dag())/2
    
    H0_Lab = 4*EC*(nN/n - ng)**2 -n*EJ*cos_phi_over_n
    
    # Compute lowest k eigenpairs
    #D, V = eigsh(H0_Lab.full(), k=dim, which='SA')  # SA = smallest algebraic eigenvalues
    
    [D,V] = np.linalg.eigh(H0_Lab.full())
    # Sort them
    idx = np.argsort(D)
    D = D[idx]
    V = V[:, idx]
    # Eigenvectors truncated
    trunc_V = V[:,0:dim]
    # Truncated Hamiltonian in diagonal form
    H_ja = qt.Qobj(np.diag(D[0:dim]))

    #charge operator for drive
    n1_op = nN/n
    # Project into eigenbasis
    n1_trunc = trunc_V.conj().T @ (n1_op.full()) @ trunc_V   # shape (dim, dim)

    return H_ja, qt.Qobj(tidy(n1_trunc))  
    
    
    
    
    
    
    