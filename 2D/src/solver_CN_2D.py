# -*- coding: utf-8 -*-
"""
Created on Fri May  1 10:19:36 2026

@author: yeily
"""

import numpy as np 
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation 
from scipy.linalg import lu_factor, lu_solve


def simu_CN_2D(alpha ,Lx , Ly , T_left , T_right , T_bottom , T_top ,T0 , N ):
  
  # Gestion de l'espace

  J = N
  I  = N

  
  hx = Lx/(N-1)
  hy = Ly/(N-1)

  x = np.linspace(0, Lx , N)             # m (maillage horizontal)
  y = np.linspace(0, Ly , N)             # m (maillage vertical)

  T_0 = 23
  CI_bord_haut = T_top
  CI_bord_bas = T_bottom
  CI_bord_droit = T_right
  CI_bord_gauche = T_left 

  ### gestion du temps ###
  tau = (Lx*Ly) / alpha ### loi d'échelle
  t_max = 3*tau  

  
  dt = min(hx, hy)**2 / alpha   # r=1 garanti, peu importe N
  Npas = int(t_max / dt)  
  t = np.linspace(0,t_max, Npas)

  rx = alpha*dt/(2*hx**2)
  ry = alpha*dt/(2*hy**2)                # m (pas spatial)

                            
  nfinal = Npas  ### permet de raccourcir la simu si régime stationanaire                             
  

  epsilon = 1e-6 * (T_top - T_bottom)   


  #heat

  T = np.full((N,N), T0, dtype=float)  
  T_2 = np.zeros((N,N)) 
  T_hist = np.zeros((N,N,Npas + 1))  # permet de gérer la dimension temporelle economiquement 


  T[0,:] = CI_bord_gauche
  T[-1,:] = CI_bord_droit
  T[:,0] = CI_bord_bas
  T[:,-1] = CI_bord_haut 

  T_2[0,:] = CI_bord_gauche
  T_2[-1,:] = CI_bord_droit
  T_2[:,0] = CI_bord_bas
  T_2[:,-1] = CI_bord_haut 

  T_hist[:,:,0] = T
 
### EQUATIONS ###


  A_x = np.eye(I-2)*(1+2*rx) + np.eye(I-2,k=1)*(-rx) + np.eye(I-2,k=-1)*(-rx) 
  lu_piv_x = lu_factor(A_x)

  A_y = np.eye(I-2)*(1+2*ry) + np.eye(I-2,k=1)*(-ry) + np.eye(I-2,k=-1)*(-ry) 
  lu_piv_y = lu_factor(A_y)



  target_frames = 150   # suffisant pour une animation fluide
  save_every = max(1, Npas // target_frames)
  T_hist = np.zeros((N,N, Npas//save_every + 2))
  frame_idx = 0
  T_hist[:,:,0] = T
  T_prev = 0 
  frame_dt = dt * save_every

  for n in range(Npas):
       T_old = T.copy()

       # demi pas 1 : implicite en x , explicite en y
       B = T[1:-1,1:-1] + (rx)*(T[1:-1,2:] - 2*T[1:-1,1:-1] + T[1:-1,:-2])
       B[0,:]  += (rx)*T[0,1:-1]
       B[-1,:] += (rx)*T[-1,1:-1]
       T_2[1:-1,1:-1] = lu_solve(lu_piv_x, B)

      
       # demi pas 2 : vice-versa 
       C = T_2[1:-1,1:-1] + (ry)*(T_2[:-2,1:-1] - 2*T_2[1:-1,1:-1] + T_2[2:,1:-1])
       C[:,0]  += (ry)*CI_bord_bas
       C[:,-1] += (ry)*CI_bord_haut
       T[1:-1,1:-1] = lu_solve(lu_piv_y, C.T).T

       # Maintien des CL
       T[0, :] = CI_bord_gauche; T[-1, :] = CI_bord_droit
       T[:, 0] = CI_bord_bas;    T[:, -1] = CI_bord_haut


       # Sauvgarde frame 

       if (n+1) % save_every == 0:
         frame_idx += 1
         T_hist[:,:,frame_idx] = T

         if frame_idx > 1 :
            T_prev = T_hist[:,:,frame_idx-1]

    ### arrêt si régime permanent atteint 

       if (np.max(np.abs(T - T_old)) < epsilon) :
         nfinal = n +1
         print(f"Régime stationnaire atteint a t = {nfinal*dt / 60:.1f} min"
               f"({nfinal*dt/3600:.1f} h ) aprés {nfinal} pas .")
         break 


  T_hist = T_hist[:,:,:frame_idx+1]

  R = { "x" : x , "y" : y , "T" : T_hist , "t" : t , "nfinal" : nfinal , "n_frames" : frame_idx +1 , "frame_dt" : frame_dt}

  return (R)


 

# afficher le dernier pas de temps
"""
plt.figure()
plt.contourf(x, y, T_hist[:, :, -1].T, levels=50, cmap='hot')
plt.colorbar(label='Température (°C)')
plt.xlabel('x')
plt.ylabel('y')
plt.title('T à t final')
plt.show()
"""

# Animation de l'évolution 


""""
R = simu_CN_2D( alpha = 1.2e-6 ,Lx = 0.3 , Ly= 0.3 , T_left =23  , T_right =  23 , T_bottom = 18 , T_top = 33 ,T0 = 23 , N = 50 )

x = R["x"]
y = R["y"]
T_hist = R["T"]
t = R["t"]
nfinal = R["nfinal"]
n_frames = R["n_frames"]
frame_dt = R["frame_dt"]


dt = t[1] - t[0]

fig, ax = plt.subplots()
im = ax.pcolormesh(x, y, T_hist[:, :, 0].T, vmin= 10 , vmax= 40, cmap='jet' , shading='gouraud')
fig.colorbar(im, ax=ax, label='Température (°C)')
ax.set_xlabel('x')
ax.set_ylabel('y')
title = ax.set_title('t = 0 h')

def evo(frame):
    im.set_array(T_hist[:, :, frame].T.ravel())
    title.set_text(f"t = {frame*frame_dt/3600:.2f} h")
    return im, title

animation = FuncAnimation(fig, evo, frames=n_frames, interval=50, blit=False)
animation.save('evolution_temperature_v2.gif', writer='pillow', fps=10, dpi = 100)

"""