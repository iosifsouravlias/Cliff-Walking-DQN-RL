import gymnasium as gym
from stable_baselines3 import DQN
import time
import os

def visualize():
    # Φορτώνουμε το μοντέλο DQN
    model_path = "models/dqn_cliff_final.zip"

    if not os.path.exists(model_path):
        print("Σφάλμα: Δεν βρέθηκε το μοντέλο. Τρέξε πρώτα το train_agent.py!")
        return

    print(f"Loading model: {model_path}")
    model = DQN.load(model_path)

    # Δημιουργία περιβάλλοντος για προβολή
    env = gym.make("CliffWalking-v1", render_mode="human")

    print("\n--- ΞΕΚΙΝΑΕΙ Η ΠΡΟΒΟΛΗ ---")
    
    for episode in range(1, 6):
        obs, _ = env.reset()
        done = False
        step_count = 0
        
        print(f"Episode {episode} starts...")
        
        while not done:
            # Ο πράκτορας αποφασίζει
            action, _ = model.predict(obs, deterministic=True)
            action = int(action)  # Μετατροπή σε αριθμό 
            
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            step_count += 1
            
            # Μικρή παύση για να παρακολουθώ την κίνηση
            time.sleep(0.15)
        
        print(f"Episode finished in {step_count} steps!")

    env.close()

if __name__ == "__main__":
    visualize()