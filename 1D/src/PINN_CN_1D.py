"""

Physics informed neural network (PINN) — Équation de la chaleur 1D

"""

import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from Crank_nicolson_1D import simu_CN_1D

torch.manual_seed(0)

# -------------------------------------------------------------------
# Paramètres physiques
# -------------------------------------------------------------------
L = 0.3             # m, longueur de la barre
alpha = 1.2e-6      # m^2/s
tau = L**2 / alpha  # loi d'échelle
t_max = 3 * tau   

T0 = 23.0        # condition initiale uniforme
T_left = 18.0    # Dirichlet bord gauche
T_right = 33.0   # Dirichlet bord droit
T_min = 15
T_max = 35

N = 20
Npas = 1000


# -------------------------------------------------------------------
# ÉTAPE 1 — Points de collocation
# -------------------------------------------------------------------
def generate_collocation_points(n_interior=2000, n_boundary=200, n_initial=200):
   x_int = torch.rand(n_interior,1,requires_grad = True)
   t_int = torch.rand(n_interior,1,requires_grad = True)
   x_bc_left, t_bc_left = torch.zeros(n_boundary,1) , torch.rand(n_boundary,1)
   x_bc_right , t_bc_right = torch.ones(n_boundary,1) , torch.rand(n_boundary,1)
   x_ic , t_ic = torch.rand(n_initial,1) , torch.zeros(n_initial,1)
    
   return {
      "x_int" : x_int  , "t_int" : t_int , "x_bc_left" : x_bc_left ,"t_bc_left" : t_bc_left, "x_bc_right" : x_bc_right ,
      "t_bc_right" : t_bc_right, "x_ic" : x_ic , "t_ic" : t_ic
   }


# -------------------------------------------------------------------
# ÉTAPE 2 — Le réseau
# -------------------------------------------------------------------
class PINN(nn.Module):
    def __init__(self, n_hidden=4, n_neurons=32):  
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2,n_neurons),          # projection de l'entrée X ( 2 dimensions ) sur l'espace des neuronnes = matrice des poids s'entrainant au fur et a mesure (32 dimensions)    
            nn.Linear(n_neurons,n_neurons),  # cf ( Y = X * W^T + b )
            nn.Tanh(),                       # [sortie]   [Poids] [biais]
            nn.Linear(n_neurons,n_neurons),
            nn.Tanh(),
            nn.Linear(n_neurons,1),
             
        )  


    def forward(self, x, t):
        xt = torch.cat([x,t], dim =1)
        T = self.net(xt)
        return T 

# -------------------------------------------------------------------
# ÉTAPE 3 — Résidu PDE via autodiff
# -------------------------------------------------------------------
def pde_residual(model, x, t, alpha_norm):

    T = model(x, t)
    dT_dt = torch.autograd.grad(T , t ,grad_outputs= torch.ones_like(T), create_graph= True)[0] # autograd ressort un tuple par defaut donc on prend le seul element qui nous interesse : [0]
    dT_dx = torch.autograd.grad(T , x ,grad_outputs= torch.ones_like(T), create_graph= True)[0]
    d2T_dx2 = torch.autograd.grad(dT_dx ,x ,grad_outputs= torch.ones_like(dT_dx), create_graph= True)[0]
    residu = dT_dt - alpha_norm * d2T_dx2
    return (residu)
    

# -------------------------------------------------------------------
# ÉTAPE 4 — Loss totale
# -------------------------------------------------------------------
def compute_loss(model, points, alpha_norm, T_left_n, T_right_n, T0_n , w_pde = 1 , w_bc = 1 , w_ic = 20):

    T_pred_left = model(points["x_bc_left"] , points["t_bc_left"])           # contrainte d'homogénéité des tenseurs pour le mse 
    T_pred_right = model(points["x_bc_right"] , points["t_bc_right"])
    T_pred_ic =  model(points["x_ic"] , points["t_ic"])

    residu = pde_residual(model , points["x_int"] , points["t_int"] , alpha_norm)

    loss_pde = nn.functional.mse_loss( residu,  torch.zeros_like(residu))  # mse loss travaille avec des tenseurs de meme taille d'ou le ...like(residu)
    loss_bc = nn.functional.mse_loss( T_pred_left, torch.full_like(T_pred_left, T_left_n)) + nn.functional.mse_loss( T_pred_right, torch.full_like(T_pred_right, T_right_n))
    loss_ic = nn.functional.mse_loss( T_pred_ic, torch.full_like(T_pred_ic, T0_n)) 

    loss_total = w_pde*loss_pde + w_ic*loss_ic + w_bc*loss_bc
    loss ={"loss_total": loss_total , "loss_pde" : loss_pde , "loss_bc": loss_bc , "loss_ic": loss_ic}

    return loss


# -------------------------------------------------------------------
# ÉTAPE 5 — Entraînement
# -------------------------------------------------------------------
def train(model, n_epochs=5000, lr=1e-3):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    # normalisation de T_left, T_right et T0 en posant T_n = (T - T_min) / (T_max - T_min), avec T_min/T_max
    # cohérents (ex: T_min=15, T_max=35)

    T_left_n = (T_left - T_min)/(T_max - T_min)
    T_right_n = (T_right - T_min)/(T_max - T_min)
    T0_n = (T0- T_min)/(T_max - T_min )
   
    # - calcul de alpha_norm ( par changement de variable dans l'équation de la diffusion )

    alpha_norm = alpha*t_max/L**2

    # - on génère les points de collocation une fois

    points = generate_collocation_points(n_interior=2000, n_boundary=200, n_initial=200)

    # - boucle : forward loss, backward, step, print la loss toutes les 500 epochs
    # permet de voir si le résau apprend de ses erreurs 

    for n in range(n_epochs):
        optimizer.zero_grad()
        loss = compute_loss(model, points , alpha_norm ,  T_left_n, T_right_n, T0_n)
        loss["loss_total"].backward()
        optimizer.step()

        if n % 500 == 0:
            print (f" loss totale : {loss['loss_total']:.5f} "
                   f" loss_pde : {loss['loss_pde']:.5f}"
                   f" loss_ic : {loss['loss_ic']:.5f}")
            
    
# -------------------------------------------------------------------
# ÉTAPE 6 — Solveur 1D classique pour validation ( ici le CN a été choisi mais d'autres auraient pu ếtre plus pertinents cf readme)

# -------------------------------------------------------------------
R = simu_CN_1D(L,alpha , T0, T_left , T_right , N , Npas )
 
# -------------------------------------------------------------------
# ÉTAPE 7 — Comparaison / visualisation
# -------------------------------------------------------------------
def compare(model, T_ref, x_ref, dt_ref):
    """
    - on choisis 3-4 instants t (ex: t=0, tau/3, 2*tau/3, tau ) (t < tau pour bien voir la diffusion )
    - pour chaque instant, in calcule la prédiction du PINN sur x_ref (en normalisant avant , et on dé-normalise la sortie après) 
    - on trace sur le même graphe : profil PINN (ligne) vs profil solveur classique (points)
    - on calcule et affiche l'erreur max entre les deux
    """

    t_instants = [0 , 0.1*tau , 0.5*tau , tau]

    R = simu_CN_1D(L,alpha , T0, T_left , T_right , N , Npas)
    x_array = R["x"]
    x_norm = x_array / L 

    for ti in t_instants:
      t_norm = np.full_like(x_norm, ti / t_max)
      x_tensor = torch.tensor(x_norm, dtype=torch.float32).reshape(-1, 1)   # forme (50, 1)
      t_tensor = torch.tensor(t_norm, dtype=torch.float32).reshape(-1, 1)

      with torch.no_grad():
        T_pred = model(x_tensor, t_tensor).numpy().flatten() *(T_max - T_min) + T_min    # le flatten permet le tracé 

      idx_ref = np.argmin(np.abs(dt_ref - ti))
      T_cn = T_ref[idx_ref, :]

      ligne, = plt.plot(x_ref, T_pred, '-', label=f"t={ti /3600:.1f}h")
      plt.plot(x_ref, T_cn, 'o', color=ligne.get_color(), markersize=3)

    plt.legend()
    plt.xlabel("x (m)")
    plt.ylabel("Température (°C)")
    plt.savefig("comparaison_pinn_cn.png", dpi=150)
      



if __name__ == "__main__":
    model = PINN()
    train(model)

    R = simu_CN_1D(L, alpha , T0 , T_left , T_right , N , Npas)
    compare(model, R["T"], R["x"], R["t"])
