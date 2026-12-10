import pygame
import sys
import random
import math

# Initialize Pygame
pygame.init()

# Set display dimensions
WIDTH, HEIGHT = 1500, 800
screen = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("Underwater Vehicle")

# Define colors
SKY_BLUE = (135, 206, 235)
DARK_ORANGE = (255, 140, 0)
DARK_GREEN = (0, 100, 0)
YELLOW = (255, 255, 0)
VIOLET = (148, 0, 211)
GOAL_COLOR = (255, 0, 0)  # Red color for the goal

# Define constants for control
MOVE_SPEED = 1
LIDAR_RANGE = 200  # LiDAR range in pixels
LIDAR_ANGLE_INCREMENT = 5  # Angle increment for LiDAR scanning in degrees

# Define the underwater vehicle class
class UnderwaterVehicle(pygame.sprite.Sprite):
    def __init__(self, x, y):
        super().__init__()
        self.image = pygame.Surface((50, 30))
        self.image.fill(DARK_ORANGE)
        self.rect = self.image.get_rect()
        self.rect.center = (x, y)
        self.speed_x = 0
        self.speed_y = 0

    def update(self, obstacles, moving_obstacles):
        # Move the vehicle
        self.rect.x += self.speed_x
        self.rect.y += self.speed_y

        # Check for collision with obstacles
        for obstacle in obstacles:
            if pygame.sprite.collide_rect(self, obstacle):
                # If collision detected, adjust vehicle's position to prevent penetration
                if self.speed_x > 0:
                    self.rect.right = obstacle.rect.left
                elif self.speed_x < 0:
                    self.rect.left = obstacle.rect.right
                if self.speed_y > 0:
                    self.rect.bottom = obstacle.rect.top
                elif self.speed_y < 0:
                    self.rect.top = obstacle.rect.bottom

        # Check for collision with moving obstacles (fish)
        for fish in moving_obstacles:
            if pygame.sprite.collide_rect(self, fish):
                # Avoid fish by reversing direction
                if self.speed_x > 0:
                    self.rect.right = fish.rect.left
                elif self.speed_x < 0:
                    self.rect.left = fish.rect.right
                if self.speed_y > 0:
                    self.rect.bottom = fish.rect.top
                elif self.speed_y < 0:
                    self.rect.top = fish.rect.bottom

    def lidar_scan(self, obstacles):
        lidar_data = []
        for angle in range(0, 360, LIDAR_ANGLE_INCREMENT):
            # Convert angle to radians
            radians = math.radians(angle)
            # Calculate endpoint of LiDAR ray
            end_x = self.rect.centerx + LIDAR_RANGE * math.cos(radians)
            end_y = self.rect.centery + LIDAR_RANGE * math.sin(radians)
            # Check for obstacle collision along the ray
            collided = False
            for obstacle in obstacles:
                if obstacle.rect.clipline((self.rect.centerx, self.rect.centery), (end_x, end_y)):
                    collided = True
                    break
            lidar_data.append((end_x, end_y, collided))
        return lidar_data

# Define the obstacle class
class Obstacle(pygame.sprite.Sprite):
    def __init__(self, x, y, width, height):
        super().__init__()
        self.image = pygame.Surface((width, height))
        self.image.fill(DARK_GREEN)
        self.rect = self.image.get_rect()
        self.rect.center = (x, y)

# Define the fish class as a moving obstacle
class Fish(pygame.sprite.Sprite):
    def __init__(self):
        super().__init__()
        self.image = pygame.Surface((20, 20))
        self.image.fill(YELLOW)
        self.rect = self.image.get_rect()
        self.rect.center = (random.randint(0, WIDTH), random.randint(0, HEIGHT))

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

# Create an instance of the underwater vehicle at position (0, 0)
vehicle = UnderwaterVehicle(0, 0)

# Create a sprite group for all sprites including vehicle, obstacles, and fish
all_sprites = pygame.sprite.Group()
all_sprites.add(vehicle)

# Create a sprite group for obstacles
obstacles = pygame.sprite.Group()

# Create obstacles
obstacle1 = Obstacle(300, 200, 100, 50)
obstacle2 = Obstacle(500, 300, 80, 120)
obstacle3 = Obstacle(700, 300, 60, 150)
obstacle4 = Obstacle(1000, 100, 70, 90)
obstacle5 = Obstacle(1200, 500, 60, 70)
obstacle6 = Obstacle(800, 600, 80, 60)
obstacle7 = Obstacle(300, 600, 100, 80)
obstacle8 = Obstacle(1100, 300, 90, 100)
obstacle9 = Obstacle(1400, 700, 70, 80)
obstacle10 = Obstacle(200, 700, 60, 90)
obstacle11 = Obstacle(1000, 200, 70, 100)
obstacle12 = Obstacle(1300, 400, 80, 70)
obstacle13 = Obstacle(1200, 400, 90, 60)

# Add obstacles to the sprite group
obstacles.add(obstacle1, obstacle2, obstacle3, obstacle4, obstacle5, obstacle6, obstacle7, obstacle8, obstacle9, obstacle10, obstacle11, obstacle12, obstacle13)
all_sprites.add(obstacle1, obstacle2, obstacle3, obstacle4, obstacle5, obstacle6, obstacle7, obstacle8, obstacle9, obstacle10, obstacle11, obstacle12, obstacle13)

# Create a sprite group for fish (moving obstacles)
fish_group = pygame.sprite.Group()
# Add fish to the group
for _ in range(10):
    fish = Fish()
    fish_group.add(fish)
    all_sprites.add(fish)

# Define the goal position
goal_position = (1499, 799)  # Position of the goal node

# Main loop
running = True
while running:
    # Event handling
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False

    # Handle manual movement with arrow keys
    keys = pygame.key.get_pressed()
    if keys[pygame.K_LEFT]:
        vehicle.speed_x = -MOVE_SPEED
    elif keys[pygame.K_RIGHT]:
        vehicle.speed_x = MOVE_SPEED
    else:
        vehicle.speed_x = 0

    if keys[pygame.K_UP]:
        vehicle.speed_y = -MOVE_SPEED
    elif keys[pygame.K_DOWN]:
        vehicle.speed_y = MOVE_SPEED
    else:
        vehicle.speed_y = 0

    # Update vehicle with obstacle and fish collision detection
    vehicle.update(obstacles, fish_group)

    # LiDAR scan for obstacles
    lidar_data = vehicle.lidar_scan(obstacles)

    # Update fish sprites
    fish_group.update()

    # Draw everything
    screen.fill(SKY_BLUE)

    # Draw obstacles
    for obstacle in obstacles:
        pygame.draw.rect(screen, DARK_GREEN, obstacle.rect)

    # Draw LiDAR rays
    for data in lidar_data:
        if data[2]:  # If collision detected
            pygame.draw.line(screen, (255, 0, 0), vehicle.rect.center, (data[0], data[1]))
        else:
            pygame.draw.line(screen, (0, 255, 0), vehicle.rect.center, (data[0], data[1]))

    # Draw the goal state as a node
    pygame.draw.circle(screen, GOAL_COLOR, goal_position, 10)  # Draw a small circle for the goal

    # Draw the black line from the vehicle to the goal
    pygame.draw.line(screen, (0, 0, 0), vehicle.rect.center, goal_position, 2)  # 2 pixels thick

    # Draw all sprites
    all_sprites.draw(screen)

    pygame.display.flip()

# Quit Pygame
pygame.quit()
sys.exit()
