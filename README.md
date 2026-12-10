# 🌊 Underwater Vehicle Path Finding and Treasure Detection

An AI-based underwater vehicle simulation designed to explore intelligent navigation, obstacle avoidance, and autonomous treasure finding in an underwater environment using Python, Deep Learning, and Reinforcement Learning.

## 📌 Project Overview

This project focuses on developing an intelligent underwater vehicle capable of navigating through a simulated underwater environment while avoiding obstacles and reaching designated target locations.

The project explores computer vision, deep learning, and reinforcement learning techniques to improve autonomous navigation and decision-making.

It consists of two implementations:
- **LiDAR-Based Underwater Navigation:** Simulates underwater vehicle movement, obstacle detection, and LiDAR-based environmental scanning.
- **AI-Based Treasure Navigation:** Implements CNN-RNN architecture and Double Deep Q-Network (Double DQN) components for intelligent navigation towards a treasure box.

## 🎯 Objectives

- Develop an underwater vehicle simulation using Python.
- Implement obstacle detection and collision avoidance.
- Visualize environmental scanning using LiDAR rays.
- Explore CNN and RNN architectures for visual feature extraction and sequential processing.
- Integrate Double DQN concepts for reinforcement-learning-based action selection.
- Navigate through dynamic underwater environments containing obstacles and moving objects.
- Reach the target destination and locate the treasure box.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming |
| Pygame | 2D underwater simulation and visualization |
| PyTorch | Deep learning and neural network implementation |
| CNN | Visual feature extraction |
| RNN (LSTM) | Sequential feature processing |
| Double DQN | Reinforcement learning |
| NumPy | Numerical operations |
| Pillow (PIL) | Image loading and preprocessing |
| Math | Geometric calculations and movement |

## ⚙️ Project Architecture

### 1. LiDAR-Based Underwater Navigation

This implementation simulates an underwater vehicle navigating through a virtual environment.

**Key Features:**
- Real-time vehicle movement.
- Static obstacle detection.
- Collision detection and prevention.
- LiDAR ray-based environmental scanning.
- Visualization of detected and free-space regions.
- Moving fish as dynamic obstacles.

**LiDAR Visualization:**
- Red rays indicate obstacle detection.
- Green rays indicate unobstructed scanning directions.

### 2. AI-Based Underwater Treasure Navigation

This implementation explores deep learning and reinforcement learning for intelligent underwater navigation.

**CNN-RNN Architecture:**

- CNN extracts spatial features from underwater environment images.
- LSTM processes sequential feature representations.
- Fully connected layers generate action-related outputs.

**Double Deep Q-Network (Double DQN):**

- Policy network selects actions.
- Target network estimates future Q-values.
- Experience replay stores previous transitions.
- Epsilon-greedy strategy supports exploration and exploitation.
- Periodic target-network synchronization stabilizes learning.

**Navigation Environment:**

- Underwater vehicle simulation.
- Multiple static obstacles with different geometric shapes.
- Moving fish and larger dynamic objects.
- Multiple navigation goals.
- Treasure box as the final destination.

## 🔄 Working Pipeline

1. Initialize the underwater simulation environment.
2. Load environmental images and initialize the neural network.
3. Extract visual features using CNN layers.
4. Process features through the LSTM network.
5. Select navigation actions using the reinforcement learning components.
6. Update the vehicle position within the simulation.
7. Detect obstacles and handle collisions.
8. Navigate through successive goals towards the treasure box.

## 📂 Repository Structure

```text
Path-Finding-of-Underwater-Vehicle-/
│
├── underwater vehicle for path finding a star.py
│
├── underwater vehicle for path finding of treasure.py
│
└── README.md
```

## 🚀 Installation and Execution

### Prerequisites

- Python 3.9+
- pip package manager



### Install Dependencies

```bash
pip install pygame torch numpy pillow
```


## 📈 Expected Outcomes

- Visual simulation of underwater vehicle navigation.
- Detection of obstacles using LiDAR ray visualization.
- Collision-aware vehicle movement.
- CNN-RNN-based visual feature processing.
- Implementation of Double DQN components for intelligent action selection.
- Navigation through underwater environments towards a treasure destination.

## 🔮 Future Enhancements

- Integrate A* and Dijkstra's algorithms for optimal path planning.
- Implement a more complete reinforcement learning training pipeline.
- Improve underwater object and treasure detection using computer vision.
- Introduce realistic underwater physics and 3D simulation.
- Integrate sensor-based navigation and real-time obstacle avoidance.
- Explore ROS integration for physical autonomous underwater vehicles (AUVs).

