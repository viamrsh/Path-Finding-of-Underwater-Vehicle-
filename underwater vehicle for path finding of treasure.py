import pygame
import sys
import random
import math
import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from collections import deque
from PIL import Image

# Initialize Pygame
pygame.init()

# Set display dimensions
WIDTH, HEIGHT = 1500, 800
screen = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("Underwater Vehicle Simulation")

# Define colors
SKY_BLUE = (135, 206, 235)
DARK_ORANGE = (255, 140, 0)
DARK_GREEN = (0, 100, 0)
YELLOW = (255, 255, 0)
VIOLET = (148, 0, 211)
GOAL_COLOR = (255, 0, 0)  # Red color for the goal
GREEN = (0, 255, 0)       # Green color for free space in LiDAR
RED = (255, 0, 0)         # Red color for obstacle detection in LiDAR
BLACK = (0, 0, 0)         # Black color for fish detection in LiDAR

# Define constants for control
MOVE_SPEED = 4.0             # Movement speed of the vehicle
LIDAR_RANGE = 180            # LiDAR range in pixels for proximity detection
AVOIDANCE_DISTANCE = 120     # Distance at which the vehicle avoids obstacles
GOAL_REACHED_DISTANCE = 20   # Distance at which the vehicle considers the goal reached

# Define weighting factors
GOAL_WEIGHT = 1.2
OBSTACLE_WEIGHT = 1.0
FISH_WEIGHT = 1.0
BIG_FISH_WEIGHT = 1.0

# Initialize speed scaling factor
speed_scaling_factor = 1.0  # Start with normal speed

# Helper function to load images with error handling
def load_image(path, size=None):
    try:
        image = pygame.image.load(path).convert_alpha()
        if size:
            image = pygame.transform.scale(image, size)
        return image
    except pygame.error as e:
        print(f"Failed to load image at {path}: {e}")
        return None

# Load fish images
fish_images = [
    load_image(r'C:\Users\Viamr\Desktop\fish\fish_1.png'),
    load_image(r'C:\Users\Viamr\Desktop\fish\fish_2.png'),
    load_image(r'C:\Users\Viamr\Desktop\fish\fish_3.png'),
    load_image(r'C:\Users\Viamr\Desktop\fish\fish_4.png'),
    load_image(r'C:\Users\Viamr\Desktop\fish\fish_5.png'),
    load_image(r'C:\Users\Viamr\Desktop\fish\fish_6.png'),
    load_image(r'C:\Users\Viamr\Desktop\fish\fish_7.png')
]
fish_images = [pygame.transform.scale(img, (50, 30)) for img in fish_images if img]

# Load big fish images
bigfish_images = [
    load_image(r'C:\Users\Viamr\Desktop\fish\fish_8.png'),
    load_image(r'C:\Users\Viamr\Desktop\fish\fish_9.png'),
    load_image(r'C:\Users\Viamr\Desktop\fish\fish_10.png')
]
bigfish_images = [pygame.transform.scale(img, (100, 80)) for img in bigfish_images if img]

# Load background images
background_images = [
    load_image(r'C:\Users\Viamr\Desktop\fish\background1.jpg'),
    load_image(r'C:\Users\Viamr\Desktop\fish\background2.jpg'),
    load_image(r'C:\Users\Viamr\Desktop\fish\background3.jpeg'),
    load_image(r'C:\Users\Viamr\Desktop\fish\background4.jpg'),
    load_image(r'C:\Users\Viamr\Desktop\fish\background5.jpg'),
    load_image(r'C:\Users\Viamr\Desktop\fish\background6.jpg'),
    load_image(r'C:\Users\Viamr\Desktop\fish\background7.jpeg')
]
background_images = [pygame.transform.scale(bg, (WIDTH, HEIGHT)) for bg in background_images if bg]

# Load the rock images
rock_images = [
    load_image(r'C:\Users\Viamr\Desktop\fish\rock.png', size=(150, 120)),
    load_image(r'C:\Users\Viamr\Desktop\fish\rock1.png', size=(150, 120)),
    load_image(r'C:\Users\Viamr\Desktop\fish\rock2.png', size=(150, 120)),
    load_image(r'C:\Users\Viamr\Desktop\fish\rock3.png', size=(150, 120)),
    load_image(r'C:\Users\Viamr\Desktop\fish\rock4.png', size=(150, 120)),
    load_image(r'C:\Users\Viamr\Desktop\fish\rock5.png', size=(150, 120)),
    load_image(r'C:\Users\Viamr\Desktop\fish\rock6.png', size=(150, 120))
]
obstacle_images = [img for img in rock_images if img]

# Define the treasure box position
TREASURE_BOX_POSITION = (WIDTH - 100, HEIGHT - 100)  # Bottom-right corner

# Helper function for Point-In-Polygon (Ray Casting algorithm)
def point_in_polygon(x, y, polygon):
    """
    Determines if a point (x, y) is inside a given polygon.

    Args:
        x (float): The x-coordinate of the point.
        y (float): The y-coordinate of the point.
        polygon (list of tuples): A list of (x, y) tuples representing the polygon's vertices.

    Returns:
        bool: True if the point is inside the polygon, False otherwise.
    """
    num = len(polygon)
    j = num - 1
    c = False
    for i in range(num):
        xi, yi = polygon[i]
        xj, yj = polygon[j]
        if ((yi > y) != (yj > y)) and \
           (x < (xj - xi) * (y - yi) / (yj - yi + 1e-9) + xi):
            c = not c
        j = i
    return c

# Function to check if the goal is within any obstacle
def is_goal_in_obstacle(goal, obstacles):
    goal_x, goal_y = goal
    for obstacle in obstacles:
        if obstacle.collidepoint(goal_x, goal_y):
            return True
    return False

# Function to generate a random goal position that does not overlap with obstacles
def generate_random_goal(obstacles):
    attempts = 0
    max_attempts = 1000
    while attempts < max_attempts:
        goal_x = random.randint(50, WIDTH - 50)
        goal_y = random.randint(50, HEIGHT - 50)
        if not is_goal_in_obstacle((goal_x, goal_y), obstacles):
            # Additional check: ensure goal is not too close to the treasure box
            distance_to_treasure = math.hypot(goal_x - TREASURE_BOX_POSITION[0], goal_y - TREASURE_BOX_POSITION[1])
            min_distance_to_treasure = 100  # Adjust as needed
            if distance_to_treasure > min_distance_to_treasure:
                return goal_x, goal_y
        attempts += 1
    print(f"Failed to generate a non-overlapping goal after {max_attempts} attempts.")
    return WIDTH // 2, HEIGHT // 2  # Fallback to center

# ====================== Double DQN Components ======================

# Define the Q-Network
class QNetwork(nn.Module):
    def __init__(self, input_channels=3, num_actions=4):
        super(QNetwork, self).__init__()
        self.conv1 = nn.Conv2d(input_channels, 32, kernel_size=8, stride=4)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=4, stride=2)
        self.conv3 = nn.Conv2d(64, 64, kernel_size=3, stride=1)
        self.fc1 = nn.Linear(7 * 7 * 64, 512)
        self.fc2 = nn.Linear(512, num_actions)
    
    def forward(self, x):
        x = torch.relu(self.conv1(x))  # Shape: (batch, 32, 37, 37)
        x = torch.relu(self.conv2(x))  # Shape: (batch, 64, 17, 17)
        x = torch.relu(self.conv3(x))  # Shape: (batch, 64, 15, 15)
        x = x.view(x.size(0), -1)      # Flatten
        x = torch.relu(self.fc1(x))    # Shape: (batch, 512)
        x = self.fc2(x)                # Shape: (batch, num_actions)
        return x

# Replay Buffer for Experience Replay
class ReplayBuffer:
    def __init__(self, capacity=10000):
        self.buffer = deque(maxlen=capacity)
    
    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))
    
    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        state, action, reward, next_state, done = map(np.stack, zip(*batch))
        return state, action, reward, next_state, done
    
    def __len__(self):
        return len(self.buffer)

# Agent implementing Double DQN
class Agent:
    def __init__(self, state_shape, num_actions, replay_buffer, device='cpu',
                 gamma=0.99, lr=1e-4, batch_size=32, epsilon_start=1.0,
                 epsilon_final=0.01, epsilon_decay=5000):
        self.num_actions = num_actions
        self.replay_buffer = replay_buffer
        self.device = device
        self.gamma = gamma
        self.batch_size = batch_size
        
        self.epsilon_start = epsilon_start
        self.epsilon_final = epsilon_final
        self.epsilon_decay = epsilon_decay
        self.epsilon_by_frame = lambda frame_idx: self.epsilon_final + \
            (self.epsilon_start - self.epsilon_final) * math.exp(-1. * frame_idx / self.epsilon_decay)
        
        self.policy_net = QNetwork(input_channels=state_shape[0], num_actions=num_actions).to(device)
        self.target_net = QNetwork(input_channels=state_shape[0], num_actions=num_actions).to(device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()
        
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=lr)
        self.loss_fn = nn.MSELoss()
        
        self.frame_idx = 0
    
    def select_action(self, state):
        epsilon = self.epsilon_by_frame(self.frame_idx)
        self.frame_idx += 1
        if random.random() > epsilon:
            with torch.no_grad():
                state = torch.FloatTensor(state).to(self.device).unsqueeze(0)  # Shape: (1, C, H, W)
                q_values = self.policy_net(state)
                action = q_values.max(1)[1].item()
        else:
            action = random.randrange(self.num_actions)
        return action
    
    def update(self):
        if len(self.replay_buffer) < self.batch_size:
            return
        
        state, action, reward, next_state, done = self.replay_buffer.sample(self.batch_size)
        
        state      = torch.FloatTensor(state).to(self.device)
        next_state = torch.FloatTensor(next_state).to(self.device)
        action     = torch.LongTensor(action).to(self.device)
        reward     = torch.FloatTensor(reward).to(self.device)
        done       = torch.FloatTensor(done).to(self.device)
        
        q_values = self.policy_net(state)
        current_q_values = q_values.gather(1, action.unsqueeze(1)).squeeze(1)
        
        # Double DQN: action selection is from policy_net, Q-value from target_net
        next_q_values = self.policy_net(next_state)
        next_actions = next_q_values.max(1)[1]
        next_q_state_values = self.target_net(next_state)
        next_q_value = next_q_state_values.gather(1, next_actions.unsqueeze(1)).squeeze(1)
        expected_q_value = reward + self.gamma * next_q_value * (1 - done)
        
        loss = self.loss_fn(current_q_values, expected_q_value.detach())
        
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
    
    def sync_target(self):
        self.target_net.load_state_dict(self.policy_net.state_dict())

# Double DQN Trainer
class DoubleDQNTrainer:
    def __init__(self, state_shape, num_actions, device='cpu'):
        self.device = device
        self.num_actions = num_actions
        self.replay_buffer = ReplayBuffer(capacity=10000)
        self.agent = Agent(state_shape, num_actions, self.replay_buffer, device=self.device)
        self.target_update_freq = 1000  # How often to update the target network
        self.learn_step_counter = 0

    def select_action(self, state):
        return self.agent.select_action(state)
    
    def store_transition(self, state, action, reward, next_state, done):
        self.replay_buffer.push(state, action, reward, next_state, done)
    
    def learn(self):
        self.agent.update()
        self.learn_step_counter += 1
        if self.learn_step_counter % self.target_update_freq == 0:
            self.agent.sync_target()

# ====================== End of Double DQN Components ======================

# CNN + RNN Model for Feature Extraction and RL
class CNNRNN(nn.Module):
    def __init__(self):
        super(CNNRNN, self).__init__()
        # CNN layers for image feature extraction
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, stride=1, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1)
        self.conv3 = nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1)

        # Pooling layer to reduce spatial dimensions
        self.pool = nn.MaxPool2d(2)

        # Calculate the flattened size after convolutional layers
        self.flattened_size = self._get_flattened_size()

        # Fully connected layers after CNN
        self.fc1 = nn.Linear(self.flattened_size, 512)
        self.fc2 = nn.Linear(512, 128)

        # RNN for learning from sequences
        self.rnn = nn.LSTM(128, 128, batch_first=True)
        self.fc3 = nn.Linear(128, 4)  # Output 4 actions: [up, down, left, right]

    def _get_flattened_size(self):
        # Create a dummy input with the same size as your input images
        dummy_input = torch.randn(1, 3, 150, 150)  # (batch_size=1, channels=3, height=150, width=150)
        dummy_output = self._forward_conv_layers(dummy_input)
        return int(dummy_output.view(-1).size(0))  # Flatten the conv output

    def _forward_conv_layers(self, x):
        # Pass through the convolutional layers
        x = torch.relu(self.conv1(x))
        x = self.pool(torch.relu(self.conv2(x)))
        x = self.pool(torch.relu(self.conv3(x)))
        return x

    def forward(self, x):
        # CNN layers
        x = self._forward_conv_layers(x)
        x = x.view(x.size(0), -1)  # Flatten the CNN output

        # Fully connected layers
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))

        # RNN layer
        x, _ = self.rnn(x.unsqueeze(0))  # Add sequence dimension for LSTM
        x = x[:, -1, :]  # Get the last output of the RNN

        # Output layer
        x = self.fc3(x)
        return x

# Define the underwater vehicle class
class UnderwaterVehicle(pygame.sprite.Sprite):
    def __init__(self, x, y, model, speed_scaling_factor=1):
        super().__init__()
        self.original_image = pygame.Surface((50, 30), pygame.SRCALPHA)
        pygame.draw.polygon(self.original_image, DARK_ORANGE, [(0, 0), (50, 15), (0, 30)])
        self.image = self.original_image.copy()
        self.rect = self.image.get_rect()
        self.rect.center = (x, y)
        self.speed_x = 0.0  # Use float for more precise movement
        self.speed_y = 0.0
        self.model = model  # RL model (CNNRNN) or QNetwork
        self.speed_scaling_factor = speed_scaling_factor  # Adjust speed after training
        self.lidar_rays = []  # Store all LiDAR rays for visualization
        self.angle = 0  # Orientation angle

        # Define radii based on sprite size
        self.radius = max(self.rect.width, self.rect.height) / 2

        # Initialize force variables for visualization
        self.current_force_x = 0.0
        self.current_force_y = 0.0

    def update(self, obstacles, fish_group, big_fish_group, goal):
        # Calculate the force towards the goal (attractive force)
        goal_force_x, goal_force_y = self.get_goal_force(goal)
        goal_force_x *= GOAL_WEIGHT
        goal_force_y *= GOAL_WEIGHT

        # Calculate the avoidance force from all obstacles and fish
        obstacle_force_x, obstacle_force_y = self.get_obstacle_force(obstacles, is_static=True)
        obstacle_force_x *= OBSTACLE_WEIGHT
        obstacle_force_y *= OBSTACLE_WEIGHT

        fish_force_x, fish_force_y = self.get_obstacle_force(fish_group)
        fish_force_x *= FISH_WEIGHT
        fish_force_y *= FISH_WEIGHT

        big_fish_force_x, big_fish_force_y = self.get_obstacle_force(big_fish_group)
        big_fish_force_x *= BIG_FISH_WEIGHT
        big_fish_force_y *= BIG_FISH_WEIGHT

        # Combine all forces
        total_force_x = goal_force_x + obstacle_force_x + fish_force_x + big_fish_force_x
        total_force_y = goal_force_y + obstacle_force_y + fish_force_y + big_fish_force_y

        # Store forces for visualization
        self.current_force_x = total_force_x
        self.current_force_y = total_force_y

        # Normalize the combined force to determine movement direction
        total_force_mag = math.sqrt(total_force_x ** 2 + total_force_y ** 2)
        if total_force_mag > 0:
            self.speed_x = (total_force_x / total_force_mag) * MOVE_SPEED * self.speed_scaling_factor
            self.speed_y = (total_force_y / total_force_mag) * MOVE_SPEED * self.speed_scaling_factor

        # Update the vehicle's position with float precision
        self.rect.x += self.speed_x
        self.rect.y += self.speed_y

        # Update orientation based on movement direction
        if self.speed_x != 0 or self.speed_y != 0:
            self.angle = math.degrees(math.atan2(-self.speed_y, self.speed_x))  # Negative y for Pygame's coordinate system
            self.image = pygame.transform.rotate(self.original_image, self.angle)
            self.rect = self.image.get_rect(center=self.rect.center)

        # Ensure the vehicle stays within screen bounds
        self.rect.x = max(0, min(self.rect.x, WIDTH - self.rect.width))
        self.rect.y = max(0, min(self.rect.y, HEIGHT - self.rect.height))

        # Combine all targets for LiDAR
        all_targets = obstacles + list(fish_group) + list(big_fish_group)
        self.lidar_rays = self.get_lidar(all_targets, lidar_range=LIDAR_RANGE)

    def get_goal_force(self, goal):
        # towards the goal
        dx, dy = goal[0] - self.rect.centerx, goal[1] - self.rect.centery
        dist = math.sqrt(dx**2 + dy**2)
        if dist > 0:
            force_x = (dx / dist) * MOVE_SPEED
            force_y = (dy / dist) * MOVE_SPEED
        else:
            force_x, force_y = 0, 0  # Already at the goal
        return force_x, force_y

    def get_obstacle_force(self, obstacles, is_static=False):
        # Avoidance from all obstacles (static or dynamic)
        force_x, force_y = 0.0, 0.0
        for obstacle in obstacles:
            if is_static:  # For static ShapeObstacle
                ox, oy = obstacle.get_center()
            else:  # For dynamic entities like fish
                ox, oy = obstacle.rect.center

            dx, dy = self.rect.centerx - ox, self.rect.centery - oy
            dist = math.sqrt(dx**2 + dy**2)
            if dist < AVOIDANCE_DISTANCE and dist > 0:
                # Apply an avoidance inversely proportional to distance
                avoidance_strength = (AVOIDANCE_DISTANCE - dist) / AVOIDANCE_DISTANCE * MOVE_SPEED * 1.5  # Adjust multiplier as needed
                force_x += (dx / dist) * avoidance_strength
                force_y += (dy / dist) * avoidance_strength
        return force_x, force_y

    def get_lidar(self, targets, lidar_range):
        """Generate and check LiDAR rays around the vehicle, assigning red for obstacle hits, black for fish hits, and green for free space."""
        lidar_rays = []
        num_rays = 12  # Adjust as needed
        angle_step = 360 / num_rays  # Spread of the rays in degrees

        for i in range(num_rays):
            angle = math.radians(i * angle_step + self.angle)  # Adjust angle based on vehicle orientation
            end_x = self.rect.centerx + lidar_range * math.cos(angle)
            end_y = self.rect.centery + lidar_range * math.sin(angle)
            hit = False
            hit_type = None  # To store the type of hit

            closest_hit_distance = float('inf')
            closest_hit_type = None
            hit_point = (end_x, end_y)

            # Iterate through all targets to find the closest hit
            for target in targets:
                if isinstance(target, ShapeObstacle):
                    if target.collidepoint(end_x, end_y):
                        dx = end_x - self.rect.centerx
                        dy = end_y - self.rect.centery
                        distance = math.hypot(dx, dy)
                        if distance < closest_hit_distance:
                            closest_hit_distance = distance
                            closest_hit_type = 'obstacle'
                            hit = True
                else:
                    if target.rect.collidepoint(end_x, end_y):
                        dx = end_x - self.rect.centerx
                        dy = end_y - self.rect.centery
                        distance = math.hypot(dx, dy)
                        if distance < closest_hit_distance:
                            closest_hit_distance = distance
                            closest_hit_type = 'fish'
                            hit = True

            # Assign color based on hit type
            if hit:
                if closest_hit_type == 'obstacle':
                    color = RED  # Red for obstacles
                elif closest_hit_type == 'fish':
                    color = BLACK  # Black for fish
                else:
                    color = RED  # Default to red if type is unknown
            else:
                color = GREEN  # Green for free space

            # Store the line (start, end, color)
            lidar_rays.append(((self.rect.centerx, self.rect.centery), (end_x, end_y), color))

        return lidar_rays

    def draw_lidar(self, screen):
        """Draw the LiDAR rays on the screen with red for obstacles, black for fish, and green for free space."""
        for line in self.lidar_rays:
            pygame.draw.line(screen, line[2], line[0], line[1], 2)  # line[2] is the color

    def handle_collision(self, closest_obstacle):
        """Handle collision by applying avoidance force based on penetration depth."""
        # Calculate vector from obstacle center to vehicle center
        vehicle_center = self.rect.center
        obstacle_center = closest_obstacle.get_center()
        dx = vehicle_center[0] - obstacle_center[0]
        dy = vehicle_center[1] - obstacle_center[1]
        distance = math.hypot(dx, dy)
        if distance == 0:
            # Prevent division by zero by assigning a default direction
            dx, dy = 1, 0
            distance = 1

        # Calculate minimal non-overlapping distance
        # Assuming both vehicle and obstacle have a radius
        vehicle_radius = self.radius
        obstacle_radius = closest_obstacle.radius
        minimal_distance = vehicle_radius + obstacle_radius

        # Calculate penetration depth
        penetration_depth = minimal_distance - distance

        if penetration_depth > 0:
            # Normalize the direction vector
            avoidance_dx = dx / distance
            avoidance_dy = dy / distance

            # Calculate avoidance strength proportional to penetration depth
            avoidance_strength = (penetration_depth / minimal_distance) * MOVE_SPEED * 2  # Adjust multiplier as needed

            # Apply avoidance force to speed
            self.speed_x += avoidance_dx * avoidance_strength
            self.speed_y += avoidance_dy * avoidance_strength

            # Optionally, move the vehicle out of collision to prevent sticking
            self.rect.x += avoidance_dx * avoidance_strength
            self.rect.y += avoidance_dy * avoidance_strength

            # Limit the maximum speed to prevent the vehicle from moving too fast
            max_speed = MOVE_SPEED * 3  # Adjust as needed
            current_speed = math.hypot(self.speed_x, self.speed_y)
            if current_speed > max_speed:
                self.speed_x = (self.speed_x / current_speed) * max_speed
                self.speed_y = (self.speed_y / current_speed) * max_speed

    def draw_forces(self, screen):
        """Draw force vectors on the screen for debugging."""
        # Starting point: vehicle center
        start_pos = self.rect.center
        # Ending point: scaled force vector for visibility
        scale = 10  # Adjust for visibility
        end_pos = (start_pos[0] + self.current_force_x * scale, start_pos[1] + self.current_force_y * scale)
        pygame.draw.line(screen, (0, 255, 0), start_pos, end_pos, 2)  # Green for total forces

# Define the fish class
class Fish(pygame.sprite.Sprite):
    def __init__(self):
        super().__init__()
        if fish_images:
            self.image = random.choice(fish_images)
        else:
            print("Fish images not loaded. Using placeholder.")
            self.image = pygame.Surface((50, 30))
            self.image.fill(DARK_GREEN)
        self.rect = self.image.get_rect()
        self.rect.center = (random.randint(0, WIDTH), random.randint(0, HEIGHT))
        self.radius = max(self.rect.width, self.rect.height) / 2

    def update(self):
        # Move the fish randomly
        self.rect.x += random.randint(-3, 3)
        self.rect.y += random.randint(-3, 3)
        # Wrap around screen edges
        if self.rect.left > WIDTH:
            self.rect.right = 0
        elif self.rect.right < 0:
            self.rect.left = WIDTH
        if self.rect.top > HEIGHT:
            self.rect.bottom = 0
        elif self.rect.bottom < 0:
            self.rect.top = HEIGHT

# Define the big fish class
class BigFish(pygame.sprite.Sprite):
    def __init__(self):
        super().__init__()
        if bigfish_images:
            self.image = random.choice(bigfish_images)
        else:
            print("Big fish images not loaded. Using placeholder.")
            self.image = pygame.Surface((80, 50))
            self.image.fill(VIOLET)
        self.rect = self.image.get_rect()
        self.rect.center = (random.randint(0, WIDTH), random.randint(0, HEIGHT))
        self.radius = max(self.rect.width, self.rect.height) / 2

    def update(self):
        # Move the big fish randomly
        self.rect.x += random.randint(-2, 2)  # Adjust speed as needed
        self.rect.y += random.randint(-2, 2)
        # Wrap around screen edges
        if self.rect.left > WIDTH:
            self.rect.right = 0
        elif self.rect.right < 0:
            self.rect.left = WIDTH
        if self.rect.top > HEIGHT:
            self.rect.bottom = 0
        elif self.rect.bottom < 0:
            self.rect.top = HEIGHT

# Define the obstacle class for different shapes using the rock images
class ShapeObstacle:
    def __init__(self, shape_type, x, y):
        self.shape_type = shape_type
        self.x = x
        self.y = y
        # Randomly select one of the obstacle images
        self.image = random.choice(obstacle_images) if obstacle_images else None
        # Define shape dimensions
        self.width = 150
        self.height = 120
        # Precompute the shape's polygon based on shape_type
        self.polygon = self.define_polygon()
        # Create a bounding rectangle
        self.rect = pygame.Rect(self.x, self.y, self.width, self.height)
        # Define radius for collision calculations
        self.radius = max(self.width, self.height) / 2

    def define_polygon(self):
        if self.shape_type == 'rectangle':
            # Define rectangle vertices
            return [
                (self.x, self.y),
                (self.x + self.width, self.y),
                (self.x + self.width, self.y + self.height),
                (self.x, self.y + self.height)
            ]
        
        elif self.shape_type == 'triangle':
            # Define triangle vertices
            return [
                (self.x + self.width / 2, self.y),
                (self.x, self.y + self.height),
                (self.x + self.width, self.y + self.height)
            ]
        elif self.shape_type == 'rhombus':
            return [
                (self.x + self.width / 2, self.y),
                (self.x + self.width, self.y + self.height / 2),
                (self.x + self.width / 2, self.y + self.height),
                (self.x, self.y + self.height / 2)
            ]
        elif self.shape_type == 'parallelogram':
            return [
                (self.x + 20, self.y),
                (self.x + self.width, self.y),
                (self.x + self.width - 20, self.y + self.height),
                (self.x, self.y + self.height)
            ]
        elif self.shape_type == 'trapezium':
            return [
                (self.x + 30, self.y),
                (self.x + 90, self.y),
                (self.x + 120, self.y + self.height),
                (self.x, self.y + self.height)
            ]
        elif self.shape_type == 'pentagon':
            angle = math.radians(72)
            center_x = self.x + self.width / 2
            center_y = self.y + self.height / 2
            radius = min(self.width, self.height) / 2
            return [
                (center_x + radius * math.cos(i * angle - math.pi / 2), 
                 center_y + radius * math.sin(i * angle - math.pi / 2)) for i in range(5)
            ]
        
        elif self.shape_type == 'kite':
            return [
                (self.x + 50, self.y),
                (self.x + 75, self.y + 50),
                (self.x + 50, self.y + 100),
                (self.x + 25, self.y + 50)
            ]
        elif self.shape_type == 'star':
            # Define a 5-pointed star
            points = []
            center_x = self.x + self.width / 2
            center_y = self.y + self.height / 2
            outer_radius = min(self.width, self.height) / 2
            inner_radius = outer_radius * 0.5
            for i in range(10):
                angle = math.radians(i * 36 - 90)  # Start at -90 degrees to point upwards
                if i % 2 == 0:
                    radius = outer_radius
                else:
                    radius = inner_radius
                x = center_x + radius * math.cos(angle)
                y = center_y + radius * math.sin(angle)
                points.append((x, y))
            return points
        else:
            return []

    def draw(self, screen):
        if self.image:
            # Blit the image at its (x, y) position
            screen.blit(self.image, (self.x, self.y))
        else:
            # Optionally, draw a placeholder if image is not available
            pygame.draw.rect(screen, DARK_GREEN, self.rect)

    def collidepoint(self, x, y):
        if self.shape_type == 'rectangle':
            rect = pygame.Rect(self.x, self.y, self.width, self.height)
            return rect.collidepoint(x, y)
        elif self.shape_type == 'circle':
            distance = math.hypot(self.x - x, self.y - y)
            return distance <= 75  # Assuming radius is 75
        elif self.shape_type in ['triangle', 'rhombus', 'parallelogram', 
                                 'trapezium', 'pentagon', 'kite', 'star']:
            return point_in_polygon(x, y, self.polygon)
        elif self.shape_type == 'oval':
            # Equation of an ellipse: ((x-h)^2)/a^2 + ((y-k)^2)/b^2 <= 1
            a = self.width / 2
            b = self.height / 2
            h = self.x + a
            k = self.y + b
            if a == 0 or b == 0:
                return False
            return ((x - h) ** 2) / (a ** 2) + ((y - k) ** 2) / (b ** 2) <= 1
        else:
            # Default to circular collision
            distance = math.hypot((self.x + self.width / 2) - x, (self.y + self.height / 2) - y)
            return distance <= self.radius  # Default radius

    def get_center(self):
        return (self.x + self.width / 2, self.y + self.height / 2)

# Create obstacles with different shapes using rock images
def create_obstacles():
    obstacles = []
    max_attempts = 1000
    attempts = 0
    while len(obstacles) < 15 and attempts < max_attempts:
        x = random.randint(150, WIDTH - 150)
        y = random.randint(150, HEIGHT - 150)
        shape_type = random.choice([
            "rectangle", "triangle", "rhombus", 
            "parallelogram", "trapezium", "pentagon", "kite", "star"
        ])  # Expanded shape types for more variety
        new_obstacle = ShapeObstacle(shape_type, x, y)
        # Ensure the new obstacle does not overlap with existing obstacles
        overlapping = False
        for obstacle in obstacles:
            if new_obstacle.rect.colliderect(obstacle.rect):
                overlapping = True
                break
        if not overlapping:
            obstacles.append(new_obstacle)
        attempts += 1
    if attempts == max_attempts:
        print(f"Reached max attempts ({max_attempts}) while creating obstacles.")
    return obstacles

# Define the dataset directory
DATASET_DIR = r"E:\picture\1498,798"

# Function to load and preprocess images from the dataset
def load_images_from_directory(directory, target_size=(150, 150)):
    images = []
    if not os.path.exists(directory):
        print(f"Dataset directory not found at {directory}.")
        return images
    for filename in os.listdir(directory):
        if filename.lower().endswith((".png", ".jpg", ".jpeg")):  # Modify based on the image formats in your dataset
            img_path = os.path.join(directory, filename)
            try:
                img = Image.open(img_path)
                img = img.resize(target_size)  # Resize the image to 150x150 for CNN input
                img = img.convert('RGB')  # Ensure image has 3 channels (RGB)
                img = torch.tensor(np.array(img) / 255.0, dtype=torch.float32).permute(2, 0, 1)  # Normalize and convert to tensor
                images.append(img)
            except Exception as e:
                print(f"Error loading image {filename}: {e}")
    if images:
        return torch.stack(images)
    else:
        return torch.empty(0)

# Instantiate the CNN-RNN model
model = CNNRNN()

# Load dataset images
dataset_images = load_images_from_directory(DATASET_DIR)
print(f"              PATHFINDING OF UNDERVEHICLE TO REACH TREASURE BOX")
print(f"Loaded {len(dataset_images)} images from the dataset.")

# Training loop (simplified)
optimizer = optim.Adam(model.parameters(), lr=0.001)
loss_fn = nn.MSELoss()

def train_with_dataset(model, dataset_images, epochs=0):
    global speed_scaling_factor  # Use global variable to adjust speed after training
    if dataset_images.numel() == 0:
        print("Empty dataset. Skipping training.")
        return
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    loss_fn = nn.MSELoss()

    for epoch in range(epochs):
        epoch_loss = 0.0  # Initialize loss for the epoch
        for img in dataset_images:
            img = img.unsqueeze(0)  # Add batch dimension
            outputs = model(img)  # Forward pass through the model
            targets = torch.zeros_like(outputs)  # Replace with actual targets for RL

            loss = loss_fn(outputs, targets)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()  # Accumulate loss for this epoch

        # Calculate average loss for the epoch
        avg_loss = epoch_loss / len(dataset_images)
        print(f"Epoch {epoch + 1}/{epochs}, Average Loss: {avg_loss:.10f}")  # 10 decimal places

    # After training, reduce the vehicle speed (e.g., by a factor of 0.8)
    speed_scaling_factor = 0.8  # Reduced from 1.0 for better balance

    # Save the model's state_dict
    torch.save(model.state_dict(), 'cnn_rnn_underwater_vehicle.pth')
    print("Model saved successfully.")

# Run the training loop only if the dataset is not empty
if len(dataset_images) > 0:
    train_with_dataset(model, dataset_images, epochs=0)  # Set epochs as needed
else:
    print("No images loaded for training.")

# Optionally, load the saved model (if needed)
# model.load_state_dict(torch.load('cnn_rnn_underwater_vehicle.pth'))
# model.eval()

# Create a sprite group for all sprites including vehicle and fish
all_sprites = pygame.sprite.Group()

# Create the underwater vehicle
vehicle = UnderwaterVehicle(100, 100, model, speed_scaling_factor=speed_scaling_factor)  # Start at (100, 100)
all_sprites.add(vehicle)

# Create a sprite group for fish and big fish
fish_group = pygame.sprite.Group()
big_fish_group = pygame.sprite.Group()

# Add 100 small fish and 13 big fish to the game
for _ in range(100):
    fish = Fish()
    fish_group.add(fish)
    all_sprites.add(fish)

for _ in range(13):
    big_fish = BigFish()
    big_fish_group.add(big_fish)
    all_sprites.add(big_fish)

# Create initial obstacles
obstacles = create_obstacles()

# Initialize the first goal
GOAL = generate_random_goal(obstacles)

# Treasure box tracking
TREASURE_BOX_REACHED = False  # Flag to indicate if the treasure box has been reached
goal_count = 0  # Track the number of goals reached

# Load the treasure box image
treasure_box_image_path = r"C:\Users\Viamr\Desktop\1000_F_839281070_59bVJJg1SecfZI6FmsiY6onWyZ3KBaZd.jpg"
treasure_box_image = load_image(treasure_box_image_path, size=(100, 100)) if os.path.exists(treasure_box_image_path) else None
if treasure_box_image is None and os.path.exists(treasure_box_image_path):
    print(f"Failed to load treasure box image at {treasure_box_image_path}. Using placeholder.")
elif not os.path.exists(treasure_box_image_path):
    print(f"Treasure box image not found at {treasure_box_image_path}")

# Function to reset the game with new goal and obstacle positions
def reset_game():
    global GOAL, obstacles, background_index
    print("Resetting game...")
    obstacles.clear()  # Clear existing obstacles
    new_obstacles = create_obstacles()  # Regenerate obstacles with new positions and shapes
    obstacles.extend(new_obstacles)
    GOAL = generate_random_goal(obstacles)
    background_index = (background_index + 1) % len(background_images)
    print("Game reset completed.")

# Function to draw the treasure box image
def draw_treasure_box(screen):
    if treasure_box_image:
        screen.blit(treasure_box_image, (TREASURE_BOX_POSITION[0] - 50, TREASURE_BOX_POSITION[1] - 50))  # Center the image
    else:
        # If treasure box image not loaded, draw a placeholder
        pygame.draw.rect(screen, YELLOW, (TREASURE_BOX_POSITION[0] - 50, TREASURE_BOX_POSITION[1] - 50, 100, 100))

# Initialize background index
background_index = 0  # Start with the first background

# Initialize font for displaying goal count
pygame.font.init()
font = pygame.font.SysFont(None, 36)  # Default font, size 36

# Initialize Double DQN Trainer 
state_shape = (3, 150, 150)  # Example state shape based on image size
num_actions = 4  # [up, down, left, right]
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
dqn_trainer = DoubleDQNTrainer(state_shape, num_actions, device=device)

# Main loop to run Pygame with obstacles, fish, and the vehicle
def game_loop():
    global GOAL, goal_count, TREASURE_BOX_REACHED, background_index, obstacles, speed_scaling_factor

    print("Entering game loop...")
    clock = pygame.time.Clock()  # To control the frame rate
    running = True
    while running:
        clock.tick(60)  # Limit to 60 FPS
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                print("Quit event detected. Exiting game loop.")
                running = False

        # Update all sprites
        vehicle.update(obstacles, fish_group, big_fish_group, GOAL)
        fish_group.update()
        big_fish_group.update()

        # Check if the vehicle has reached the goal or treasure box
        dx, dy = vehicle.rect.centerx - GOAL[0], vehicle.rect.centery - GOAL[1]
        distance_to_goal = math.sqrt(dx**2 + dy**2)

        # Goal reached or treasure box reached
        if distance_to_goal < GOAL_REACHED_DISTANCE:
            goal_count += 1
            print(f"Goal reached! Total goals: {goal_count}")

            if goal_count == 10:
                # Set the 11th goal as the treasure box
                GOAL = TREASURE_BOX_POSITION
                print("Goal set to treasure box position.")
            elif goal_count == 11 and not TREASURE_BOX_REACHED:
                # The vehicle has reached the treasure box
                print("Treasure box is reached!")
                TREASURE_BOX_REACHED = True
                running = False  # End the game
            else:
                # Reset the game with a new goal and obstacles
                reset_game()

        # Draw the new background
        if background_images:
            screen.blit(background_images[background_index], (0, 0))  # Corrected: use background_index
        else:
            screen.fill(SKY_BLUE)  # Fallback background

        # Draw obstacles
        for obstacle in obstacles:
            obstacle.draw(screen)

        # Draw the goal or treasure box
        if goal_count >= 10:
            draw_treasure_box(screen)  # Draw the treasure box image after the 10th goal
        else:
            pygame.draw.circle(screen, GOAL_COLOR, (int(GOAL[0]), int(GOAL[1])), 10)  # Draw the red goal

        # Draw fish and big fish
        fish_group.draw(screen)
        big_fish_group.draw(screen)
        all_sprites.draw(screen)

        # Draw the LiDAR rays
        vehicle.draw_lidar(screen)

        # Draw force vectors for debugging
        vehicle.draw_forces(screen)

        # Draw the white line between the vehicle and the goal
        pygame.draw.line(screen, (255, 255, 255), vehicle.rect.center, GOAL, 2)

        # Draw the number of goals reached on the screen
        goal_text = font.render(f"Goals Reached: {goal_count}", True, (255, 255, 255))  # White color
        screen.blit(goal_text, (10, 10))  # Position at top-left corner

        # Optional: Visualize collision points for testing
        # Example: Draw a point where the vehicle is
        pygame.draw.circle(screen, (0, 0, 255), (int(vehicle.rect.centerx), int(vehicle.rect.centery)), 5)

        # Initialize a flag to check collision
        collision_detected = False
        closest_obstacle = None
        min_distance = float('inf')

        # Check for collision with any obstacle using bounding rectangles
        for obstacle in obstacles:
            if vehicle.rect.colliderect(obstacle.rect):
                collision_detected = True
                # Calculate the distance between centers
                vehicle_center = vehicle.rect.center
                obstacle_center = obstacle.get_center()
                current_distance = math.hypot(vehicle_center[0] - obstacle_center[0],
                                              vehicle_center[1] - obstacle_center[1])
                if current_distance < min_distance:
                    min_distance = current_distance
                    closest_obstacle = obstacle
               # print(f"Collision detected with {obstacle.shape_type} at ({vehicle_center[0]:.2f}, {vehicle_center[1]:.2f})")

        if collision_detected and closest_obstacle:
            # Apply an Avoidance Force based on obstacle proximity
            vehicle.handle_collision(closest_obstacle)

        pygame.display.flip()

    pygame.quit()
    sys.exit()
    print("Exited game loop.")

# Run the game loop
if __name__ == "__main__":
    print("Starting main execution...")
    game_loop()
    print("Main execution completed.")


