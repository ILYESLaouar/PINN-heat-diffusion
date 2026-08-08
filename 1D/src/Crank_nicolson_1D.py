# -*- coding: utf-8 -*-
"""
Created on Tue May  5 09:30:15 2026

@author: yeily
"""

import numpy as np 
import matplotlib.pyplot as plt
from scipy.linalg import lu_factor, lu_solve


def simu_CN_1D(L , alpha , T0 , T_left , T_right ,N , Npas):
# Valeurs numériques

  dx = L/(N-1) 
  x = np.linspace(0,L,N)
  tau = L**2 / alpha 
  t_max = 3*tau
  t = np.linspace(0,t_max, Npas)
  dt = t[1] - t[0]                           
  r = alpha*dt/dx**2

  A = np.eye(N-2)*(1+r) + np.eye(N-2,k=1)*(-r/2) + np.eye(N-2,k=-1)*(-r/2) 
  lu , piv = lu_factor(A)

  B = np.diag([1-r]*(N-2),k=0) + np.diag([r/2]*(N-3),k=1) +  np.diag([r/2]*(N-3),k=-1)

  T = np.zeros((Npas , N)) 


  T[0,1:-1] = T0
  T[:,0] = T_left
  T[:,-1] = T_right
 
  for n in range(Npas-1):
    b = T[n,1:-1]
    b = B.dot(b)
    b[-1] += (r/2) *( T[n+1, -1] + T[n, -1])  # contribution CL droite au temps n+1 et n
    b[0] += (r/2)*(T[n+1, 0] + T[n, 0])

    T[n+1,1:-1] = lu_solve((lu,piv),b)
    

  R = { "T": T , "x": x , "t": t }
  return( R)




### verif si sa marche 
N = 500
Npas = 10000
L = 0.3
alpha = 1.2e-6
T0 = 23
T_left = 18
T_right = 23
R = simu_CN_1D(L,alpha,T0,T_left,T_right, N ,Npas)

"""
plt.figure(figsize=(8, 5))
mesh = plt.pcolormesh(R["x"], R["t"] / 3600, R["T"] , cmap='jet', shading='auto')
cbar = plt.colorbar(mesh)
cbar.set_label('Température (°C)')
plt.xlabel('Espace x (m)')
plt.ylabel('Temps t (h)')
plt.title('Carte de Température T(x, t)')

plt.tight_layout()
plt.savefig("carte_temperature.png", dpi=300)
print("Image enregistrée sous 'carte_temperature.png' !")

"""




    