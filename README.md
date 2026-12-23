# Silicon Wafer Thermal Stress Analysis at 163°C

Steady-state thermal and thermoelastic finite element analysis of a partially immersed silicon wafer in a 163°C phosphoric acid bath.

## 1. Overview

This Python model solves heat conduction with convection on both wafer faces and the circular rim, followed by a two-dimensional plane-stress thermoelastic analysis. Temperature-dependent silicon thermal expansion is included. The wafer is partially immersed in a hot bath and exposed to ambient air above the liquid level.

## 2. Model Configuration

| Parameter | Value |
| --- | ---: |
| Wafer diameter | 300 mm |
| Wafer thickness | 1 mm |
| Bath | 85 wt% phosphoric acid (assumed) |
| Bath temperature | 163°C |
| Ambient air temperature | 25°C |
| Liquid level (y) | -60 mm |
| Liquid convection coefficient | 264.57 W/(m² K) |
| Air convection coefficient | 5.56 W/(m² K) |
| Silicon thermal conductivity | 130 W/(m K) |
| Young's modulus | 130 GPa |
| Poisson's ratio | 0.28 |
| Stress-free reference temperature | 25°C |
| Nominal mesh spacing | 4 mm |
| Mesh nodes | 4,587 |
| Triangular elements | 8,934 |

Convection coefficients are prescribed modeling inputs, not experimentally validated values. The mechanical constraints remove rigid-body modes only. No mechanical loading, contact clamping, radiation, or through-thickness temperature gradient is included.

## 3. Governing Equations

### 3.1 Steady-State Heat Transfer

The thickness-averaged temperature field satisfies the heat balance

$$
-kt\nabla^2 T+2h(T-T_\infty)=0
$$

Here, k is thermal conductivity, t is wafer thickness, and h is the local convection coefficient. The factor 2 represents convection on both large faces. The ambient temperature is 163°C below the liquid level and 25°C above it.

The circular rim obeys the Robin boundary condition

$$
-k\nabla T\cdot\mathbf n=h(T-T_\infty)
$$

The assembled thermal finite element equation is

$$
(\mathbf K_c+\mathbf K_f+\mathbf K_r)\mathbf T=\mathbf f_f+\mathbf f_r
$$

The subscripts c, f, and r denote internal conduction, face convection, and rim convection, respectively. Face convection is integrated using lumped contributions and element-centroid region classification. Rim edges crossing the liquid level are split and integrated separately.

### 3.2 Temperature-Dependent Thermal Expansion

The silicon thermal expansion coefficient follows Okada and Tokumaru (1984), with temperature in kelvin:

$$
\alpha(T_K)=10^{-6}[3.725(1-e^{-0.00588(T_K-124)})+0.0005548T_K]
$$

The thermal strain is integrated from the stress-free reference temperature:

$$
\varepsilon_{th}(T)=\int_{298.15}^{T+273.15}\alpha(s)\,ds
$$

Here T is the local temperature in degrees Celsius. The isotropic in-plane thermal strain vector is

$$
\boldsymbol\varepsilon_{th}=\varepsilon_{th}[1,1,0]^\mathsf{T}
$$

### 3.3 Plane-Stress Thermoelasticity

The strain-displacement and constitutive relations are

$$
\boldsymbol\varepsilon=\mathbf B\mathbf u
$$

$$
\boldsymbol\sigma=\mathbf D(\boldsymbol\varepsilon-\boldsymbol\varepsilon_{th})
$$

For each constant-strain triangular element of area A, the stiffness and thermal force are

$$
\mathbf K_e=tA\mathbf B^\mathsf{T}\mathbf D\mathbf B
$$

$$
\mathbf f_{th,e}=tA\mathbf B^\mathsf{T}\mathbf D\boldsymbol\varepsilon_{th}
$$

The assembled system is solved for the in-plane displacement vector:

$$
\mathbf K\mathbf u=\mathbf f_{th}
$$

### 3.4 Principal Stress Evaluation

$$
\sigma_1=\frac{\sigma_x+\sigma_y}{2}+\sqrt{\left(\frac{\sigma_x-\sigma_y}{2}\right)^2+\tau_{xy}^2}
$$

$$
\sigma_2=\frac{\sigma_x+\sigma_y}{2}-\sqrt{\left(\frac{\sigma_x-\sigma_y}{2}\right)^2+\tau_{xy}^2}
$$

Positive stress denotes tension; negative stress denotes compression. This is a membrane thermal-stress model, not a bending model. Raw element stresses are reported separately from area-weighted nodal recovery used for contour visualization.

## 4. Computational Workflow

```mermaid
flowchart TD
    A[Wafer geometry and triangular mesh] --> B[Face and rim convection at 163 C and 25 C]
    B --> C[Steady-state heat conduction FEM]
    C --> D[Temperature-dependent thermal strain]
    D --> E[Plane-stress thermoelastic FEM]
    E --> F[Principal stresses and contour visualization]
```

## 5. Representative Results

### Temperature Distribution

<img width="212" height="212" alt="image" src="https://github.com/user-attachments/assets/26fcd9aa-a38a-400d-a6e7-f50a65e83128" />

### Maximum Principal Stress

<img width="244" height="205" alt="image" src="https://github.com/user-attachments/assets/692db6a5-2528-4d08-bf15-478283a0159a" />

| Output | Value |
| --- | ---: |
| Minimum wafer temperature | 63.231°C |
| Maximum wafer temperature | 162.887°C |
| Maximum principal stress (raw element) | 4.218715 MPa |
| Maximum principal stress (recovered node) | 4.066309 MPa |
| Maximum principal stress at the liquid level (recovered) | 1.042906 MPa |
| Minimum principal stress (recovered node) | -5.161103 MPa |
| Y-direction stress range (recovered node) | -4.160864 to 2.419047 MPa |

The original archived 163°C element maximum was 4.219736 MPa. The reproduced result differs by approximately 0.024%. The repository uses rounded convection coefficients and does not claim exact reproduction. Mesh-independent local stress and experimental validation have not been established.

## 6. Execution

Install the dependencies and run the solver:

```bash
pip install -r requirements.txt
python wafer_thermal_fem.py
```

The solver writes contour PNGs, nodal fields, element stresses, mesh connectivity, liquid-level profiles, and a numerical summary to `results/163C/`.

## 7. Reference

Okada, Y., and Tokumaru, Y. (1984). Precise determination of lattice parameter and thermal expansion coefficient of silicon between 300 and 1500 K. Journal of Applied Physics, 56, 314–320. https://doi.org/10.1063/1.333965

## 8. Limitations

This model represents a steady-state, isotropic, linear-elastic, thickness-averaged wafer with prescribed convection coefficients. It does not simulate the transient immersion stage, quartz contact, hydrodynamic forces, or crack propagation.
