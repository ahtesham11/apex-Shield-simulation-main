# APEX-NAV Visual Design System

This document specifies the visual language used across the 3D rendering and 2D overlays.

## Element Colors & Types

| Element | Color | Style | Meaning |
| :--- | :--- | :--- | :--- |
| **Static Obstacle** | `#9ca3af` (Gray) | Wireframe Sphere | A fixed obstacle in the environment. |
| **Dynamic Obstacle** | `#ef4444` (Red) | Wireframe + Ring | A moving obstacle following a sine path. |
| **Goal** | `#fbbf24` (Gold) | Star Marker | Target destination at (17, 17, 7). |
| **Start Zone** | `#3b82f6` (Blue) | Dashed Box | Launch area within [1, 3]³. |
| **LiDAR Hits** | `#ffffff` (White) | Dashed Lines | Distance sensor readings from drone to obstacles. |
| **APF Force** | `#ef4444` (Red) | Solid Arrow | Classical APF repulsive/attractive force vector. |
| **IIFDS Flow** | `#3b82f6` (Blue) | Solid Arrow | Dynamic flow field direction. |

## UAV Algorithm Identification

| Algorithm | Color | Marker | Description |
| :--- | :--- | :--- | :--- |
| **APF** | `#fb923c` (Orange) | Triangle (`^`) | Artificial Potential Field. Susceptible to local minima. |
| **IIFDS** | `#a78bfa` (Purple) | Square (`s`) | Improved Interference Fluid Dynamical System. |
| **DDPG** | `#f472b6` (Pink) | Diamond (`D`) | Deep Deterministic Policy Gradient (Baseline). |
| **TD3** | `#22d3ee` (Cyan) | Circle (`o`) | Twin Delayed DDPG (Strong RL). |
| **APEX-NAV** | `#84cc16` (Green) | Star (`*`) | Hybrid DRL with β-gating. |

## Layout Rules

- Main 3D view occupies 60% of the horizontal space.
- The Narrative Panel occupies 40% of the space on the right, providing context.
- A 2D Map Inset is overlayed in the bottom left of the 3D view for easy distance/path comparisons.
