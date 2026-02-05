import gymnasium as gym
from stable_baselines3 import DQN
import os

# Φάκελοι για αποθήκευση
MODELS_DIR = "models"
LOGS_DIR = "training_logs"

os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(LOGS_DIR, exist_ok=True)

def train():
    print("--- Start Training: Cliff Walking with DQN ---")

    # Δημιουργία περιβάλλοντος (v1)
    env = gym.make("CliffWalking-v1", render_mode=None)

    # Ορίζω το μοντέλο DQN 
    model = DQN(
        "MlpPolicy",
        env,
        learning_rate=0.0005,      
        buffer_size=50000,         
        learning_starts=1000,      # Πότε αρχίζει να μαθαίνει
        batch_size=32,
        exploration_fraction=0.5,  
        exploration_final_eps=0.05,
        verbose=1,
        tensorboard_log=LOGS_DIR
    )

    print("Training started... (Wait 1-2 minutes)")
    
    # Εκπαίδευση για 150.000 βήματα
    model.learn(total_timesteps=150000, progress_bar=True)

    # Αποθήκευση
    model.save(f"{MODELS_DIR}/dqn_cliff_final")
    print("--- Training Completed! Model Saved. ---")

if __name__ == "__main__":
    train()