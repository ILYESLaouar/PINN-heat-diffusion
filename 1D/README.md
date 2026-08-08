# PINN-heat-diffusion
Solving the 1D heat equation with a physics informed neural network ( PINN ) , compared to a classic solving method ( Crank-Nicolson )
## Context 
Personal project realized during the 2026 summer and appears as an introduction to my self-learning route in PINNs .
The project is the start of a bigger projects involving the resolution of the heat equation in 2D ( ADI sheme ) with the long term goal 
of ML surrogate modelling applied in physics simulation

## Theory
The 1D heat equation solved here is : dT/dt = alpha*d²T/dx²

with Dirichlet boundary conditions ( T_left , T_right ) and a uniform initial condition T0 .

The PINN is trained by minimizing a composite loss : loss_total = w_pde * loss_pde + w_bc * loss_bc + w_ic * loss_ic

loss_pde is the PDE residual computed with autodiff , loss_bc and loss_ic enforce the boundary and initial conditions .

One thing i had to fix is the weight w_ic , set to 20 instead of 1 . Without it the network tends to ignore the initial condition and converges toward a trivial stationary solution , since this solution already satisfies the PDE almost perfectly ( residual close to 0 ) and loss_pde is computed on way more collocation points than loss_ic .

## Results
![PINN vs Crank-Nicolson comparison](results/comparaison_pinn_cn.png)

The PINN ( lines ) follows closely the Crank-Nicolson reference ( dots ) at different time steps , including the initial flat profile and the convergence toward the stationary regime .

## Known limitations
- Numerical oscillations in the Crank-Nicolson reference near t=0 ( visible on the t=2.1h curve ) , caused by a corner discontinuity between the initial condition ( T0=23°C ) and the boundary conditions ( T_left=18°C , T_right=33°C ) . CN doesn't damp high frequencies well when facing this kind of discontinuity , unlike an implicit Euler scheme .
- Fix identified but not implemented yet : Rannacher time-stepping ( a few implicit Euler steps before switching to CN ) to damp the initial transient .

## Installation
```bash
pip install -r requirements.txt
python src/pinn_1d.py
```

## Next steps
- Extend to 2D heat diffusion ( ADI Crank-Nicolson scheme )
- Implement Rannacher time-stepping to fix the CN oscillations
