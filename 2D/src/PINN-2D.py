"""

Physics informed neural network (PINN) — Équation de la chaleur 2D

"""

import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

from solver_CN_2D import simu_CN_2D

torch.manual_seed(0)

# -------------------------------------------------------------------
# Paramètres physiques
# -------------------------------------------------------------------
Lx = 0.3      # longueur du domaine
Ly = 0.3      # hauteur du domaine  

L = Lx

alpha = 1.2e-6      # m^2/s
tau = L**2 / alpha  # loi d'échelle
t_max = 3 * tau   

T0 = 23.0        # condition initiale uniforme
T_left = 23.0     # Dirichlet bord gauche
T_right =  23.0    # Dirichlet bord droit
T_top =  33.0
T_bottom = 18.0

T_min = 15.0
T_max = 35

N = 20
Npas = 1000


# -------------------------------------------------------------------
# ÉTAPE 1 — Points de collocation
# -------------------------------------------------------------------
def generate_collocation_points(n_interior=2000, n_boundary=200, n_initial=200):
   x_int = torch.rand(n_interior,1,requires_grad = True)
   y_int = torch.rand(n_interior,1,requires_grad = True)
   t_int = torch.rand(n_interior,1,requires_grad = True)

   # bord bas ( y = 0 )
   x_bc_bottom, y_bc_bottom, t_bc_bottom = torch.rand(n_boundary,1) , torch.zeros(n_boundary,1) , torch.rand(n_boundary , 1)

   # bord gauche ( x =0)
   x_bc_left ,y_bc_left, t_bc_left = torch.zeros(n_boundary,1) , torch.rand(n_boundary,1) , torch.rand(n_boundary ,1)

   # bord droit ( x = Lx)
   x_bc_right ,y_bc_right, t_bc_right = torch.ones(n_boundary,1) , torch.rand(n_boundary,1) , torch.rand(n_boundary ,1)

   # bord haut ( y = Ly)
   x_bc_top ,y_bc_top, t_bc_top = torch.rand(n_boundary,1) , torch.ones(n_boundary,1) , torch.rand(n_boundary ,1)

   # conditions initiales 
   x_ic ,y_ic, t_ic = torch.rand(n_initial,1) , torch.zeros(n_initial,1) , torch.zeros(n_initial,1)

    
   return {
      "x_int" : x_int  ,"y_int" : y_int, "t_int" : t_int ,

      "x_bc_left" : x_bc_left , "y_bc_left" : y_bc_left ,"t_bc_left" : t_bc_left, 

      "x_bc_right" : x_bc_right , "y_bc_right" : y_bc_right, "t_bc_right" : t_bc_right, 

      "x_bc_bottom" : x_bc_bottom , "y_bc_bottom" : y_bc_bottom ,"t_bc_bottom" : t_bc_bottom, 

      "x_bc_top" : x_bc_top , "y_bc_top" : y_bc_top, "t_bc_top" : t_bc_top,

      "x_ic" : x_ic , "y_ic" : y_ic , "t_ic" : t_ic
   }


# -------------------------------------------------------------------
# ÉTAPE 2 — Le réseau  ( entrée 3D : x , y ,t )
# -------------------------------------------------------------------
class PINN(nn.Module):
    def __init__(self, n_hidden=4, n_neurons=32):  
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(3,n_neurons),          # projection de l'entrée X ( 3 dimensions ) sur l'espace des neuronnes = matrice des poids s'entrainant au fur et a mesure (32 dimensions) 
            nn.Tanh(),      
            nn.Linear(n_neurons,n_neurons),  # cf ( Y = X * W^T + b )
            nn.Tanh(),                       # [sortie]   [Poids] [biais]
            nn.Linear(n_neurons,n_neurons),
            nn.Tanh(),
            nn.Linear(n_neurons,1),
             
        )  


    def forward(self, x,y, t):
        xyt = torch.cat([x,y,t], dim =1)
        T = self.net(xyt)
        return T 

# -------------------------------------------------------------------
# ÉTAPE 3 — Résidu PDE via autodiff
# -------------------------------------------------------------------
def pde_residual(model, x, y, t, alpha_norm):

    T = model(x, y, t)
    dT_dt = torch.autograd.grad(T , t ,grad_outputs= torch.ones_like(T), create_graph= True)[0] # autograd ressort un tuple par defaut donc on prend le seul element qui nous interesse : [0]

    dT_dx = torch.autograd.grad(T , x ,grad_outputs= torch.ones_like(T), create_graph= True)[0]
    d2T_dx2 = torch.autograd.grad(dT_dx ,x ,grad_outputs= torch.ones_like(dT_dx), create_graph= True)[0]

    dT_dy = torch.autograd.grad(T , y ,grad_outputs= torch.ones_like(T), create_graph= True)[0]
    d2T_dy2 = torch.autograd.grad(dT_dy ,y ,grad_outputs= torch.ones_like(dT_dx), create_graph= True)[0]
    




    residu = dT_dt - alpha_norm * (d2T_dx2 + d2T_dy2)
    return (residu)

# -------------------------------------------------------------------
# ÉTAPE 4 — Loss totale
# -------------------------------------------------------------------
def compute_loss(model, points, alpha_norm, T_left_n, T_right_n, T_bottom_n, T_top_n, T0_n , w_pde = 1 , w_bc_bottom= 1 ,w_bc_top = 1,w_bc_right= 1,w_bc_left= 1, w_ic = 20):

    T_pred_left = model(points["x_bc_left"] ,points["y_bc_left"] , points["t_bc_left"])           # contrainte d'homogénéité des tenseurs pour le mse 
    T_pred_right = model(points["x_bc_right"] ,points["y_bc_right"] , points["t_bc_right"])
    T_pred_bottom = model(points["x_bc_bottom"] , points["y_bc_bottom"], points["t_bc_bottom"])
    T_pred_top = model(points["x_bc_top"] , points["y_bc_top"], points["t_bc_top"])
    T_pred_ic =  model(points["x_ic"] , points["y_ic"] , points["t_ic"])

    residu = pde_residual(model , points["x_int"] , points["y_int"] , points["t_int"] , alpha_norm)

    loss_pde = nn.functional.mse_loss( residu,  torch.zeros_like(residu))  # mse loss travaille avec des tenseurs de meme taille d'ou le ...like(residu)


    loss_bc_left = nn.functional.mse_loss(T_pred_left, torch.full_like(T_pred_left, T_left_n))
    loss_bc_right = nn.functional.mse_loss(T_pred_right, torch.full_like(T_pred_right, T_right_n))
    loss_bc_bottom = nn.functional.mse_loss(T_pred_bottom, torch.full_like(T_pred_bottom, T_bottom_n))
    loss_bc_top = nn.functional.mse_loss(T_pred_top, torch.full_like(T_pred_top, T_top_n))

    loss_bc = (w_bc_left * loss_bc_left + w_bc_right * loss_bc_right
               + w_bc_bottom * loss_bc_bottom + w_bc_top * loss_bc_top)


    loss_ic = nn.functional.mse_loss( T_pred_ic, torch.full_like(T_pred_ic, T0_n)) 


    loss_total = w_pde*loss_pde + w_ic*loss_ic + loss_bc

    loss = {"loss_total": loss_total, "loss_pde": loss_pde,
            "loss_bc_left": loss_bc_left, "loss_bc_right": loss_bc_right,
            "loss_bc_bottom": loss_bc_bottom, "loss_bc_top": loss_bc_top,
            "loss_ic": loss_ic}
    
    return loss


# -------------------------------------------------------------------
# ÉTAPE 5 — Entraînement
# -------------------------------------------------------------------
def train(model, n_epochs=30000, lr=1e-3):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    # normalisation de T_left, T_right et T0 en posant T_n = (T - T_min) / (T_max - T_min), avec T_min/T_max
    # cohérents (ex: T_min=15, T_max=35)

    T_bottom_n = (T_bottom - T_min)/(T_max - T_min)
    T_top_n = (T_top - T_min)/(T_max - T_min)
    T_left_n = (T_left - T_min)/(T_max - T_min)
    T_right_n = (T_right - T_min)/(T_max - T_min)
    T0_n = (T0- T_min)/(T_max - T_min )
   
    # - calcul de alpha_norm ( par changement de variable dans l'équation de la diffusion )

    alpha_norm = alpha*t_max/(Lx*Ly)

    # - on génère les points de collocation une fois

    points = generate_collocation_points(n_interior=2000, n_boundary=200, n_initial=200)

    # - boucle : forward loss, backward, step, print la loss a différents instants durant le process
    # permet de voir si le résau apprend de ses erreurs 

    for n in range(n_epochs):
        optimizer.zero_grad()
        loss = compute_loss(model, points , alpha_norm ,  T_left_n, T_right_n, T_bottom_n, T_top_n, T0_n)
        loss["loss_total"].backward()
        optimizer.step()

        if n % 2000 == 0:
            print(f" loss totale : {loss['loss_total']:.5f}"
                  f" | bottom : {loss['loss_bc_bottom']:.5f}"
                  f" | top : {loss['loss_bc_top']:.5f}"
                  f" | left : {loss['loss_bc_left']:.5f}"
                  f" | right : {loss['loss_bc_right']:.5f}"
                  f" | ic : {loss['loss_ic']:.5f}")
    
# -------------------------------------------------------------------
# ÉTAPE 6 — Solveur 2D pour comparaison ( ici Cranck nicolson avec méthode ADI ) 

R = simu_CN_2D(alpha ,Lx , Ly , T_left , T_right , T_bottom , T_top ,T0 , N )

 
# -------------------------------------------------------------------
# ÉTAPE 7 — Comparaison / visualisation
# -------------------------------------------------------------------
def compare(model, R ):
    
    x_ref , y_ref , T_hist , n_frames , frame_dt = R["x"] , R["y"] , R["T"] , R["n_frames"] , R["frame_dt"]

    X , Y = np.meshgrid(x_ref , y_ref , indexing="ij")

    X_norm = torch.tensor((X/Lx).flatten(), dtype = torch.float32).reshape(-1,1)

    Y_norm =  torch.tensor((Y/Ly).flatten(), dtype = torch.float32).reshape(-1,1)

    x_array = R["x"]
    x_norm = x_array / Lx

    y_array = R["y"]
    y_norm = y_array / Ly

    x = R["x"]
    y = R["y"]
    T_hist = R["T"]
    t = R["t"]
    nfinal = R["nfinal"]
    n_frames = R["n_frames"]
    frame_dt = R["frame_dt"]
    dt = t[1] - t[0]

    T_pred_hist = np.zeros_like(T_hist)

    with torch.no_grad():
        for f in range(n_frames):
            t_phys = f * frame_dt
            t_norm = torch.full_like(X_norm, t_phys / t_max)
            T_pred = model(X_norm, Y_norm, t_norm).numpy().reshape(X.shape)
            T_pred_hist[:, :, f] = T_pred * (T_max - T_min) + T_min
 
    erreur_hist = np.abs(T_pred_hist - T_hist)

    rmse = np.sqrt(np.mean((T_pred_hist - T_hist)**2))
    erreur_relative = rmse / (T_max - T_min) * 100 ### en %
    print(f"Erreur RMSE relative : {erreur_relative:.2f} %")


 
    fig, axs = plt.subplots(1, 3, figsize=(15, 4))
    im0 = axs[0].pcolormesh(x_ref, y_ref, T_pred_hist[:, :, 0].T, vmin=10, vmax=40, cmap='jet', shading='gouraud')
    axs[0].set_title("PINN")
    fig.colorbar(im0, ax=axs[0], label="T (°C)")
 
    im1 = axs[1].pcolormesh(x_ref, y_ref, T_hist[:, :, 0].T, vmin=10, vmax=40, cmap='jet', shading='gouraud')
    axs[1].set_title("CN (référence)")
    fig.colorbar(im1, ax=axs[1], label="T (°C)")
 
    im2 = axs[2].pcolormesh(x_ref, y_ref, erreur_hist[:, :, 0].T, vmin=0, vmax=5, cmap='Reds', shading='gouraud')
    axs[2].set_title("Erreur absolue")
    fig.colorbar(im2, ax=axs[2], label=" ΔT (°C)")

    for ax in axs:
        ax.set_xlabel("x(m)")
        ax.set_ylabel("y(m)")
        ax.set_aspect('equal')
 
    suptitle = fig.suptitle("t = 0.00 h")
 
    def evo(frame):
        im0.set_array(T_pred_hist[:, :, frame].T.ravel())
        im1.set_array(T_hist[:, :, frame].T.ravel())
        im2.set_array(erreur_hist[:, :, frame].T.ravel())
        suptitle.set_text(f"t = {frame*frame_dt/3600:.2f} h")
        return im0, im1, im2
 
    animation = FuncAnimation(fig, evo, frames=n_frames, interval=50, blit=False)
    animation.save('comparaison_pinn_cn.gif', writer='pillow', fps=10, dpi=100)
    print("*** Comparaison enrengistré sous comparaison_pinn_cn.gif ***")

 
 
if __name__ == "__main__":
    model = PINN()
    train(model)
 
    R = simu_CN_2D(alpha, Lx, Ly, T_left, T_right, T_bottom, T_top, T0, N)
    compare(model, R)
 
