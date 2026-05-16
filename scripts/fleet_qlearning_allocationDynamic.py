# fleet_qlearning_allocationDynamic.py
import numpy as np
import random
import copy

class OptimizedQLearningAllocator:
    def __init__(self, num_vehicles, alpha=0.1, gamma=0.9, epsilon=1.0):
        self.q_table = {}
        self.num_vehicles = num_vehicles
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        
    def get_state(self, task):
        """ 
        Refined State Space: 3x3 Grid (9 sectors) + Urgency Bins.
        This provides a coarse enough state space for the Q-table to converge quickly.
        """
        # 3x3 Grid based on 100x100 map (0, 1, 2 for x and y)
        x_bin = min(int(task['Task Position (x, y)'][0] // 34), 2)
        y_bin = min(int(task['Task Position (x, y)'][1] // 34), 2)
        grid_sector = y_bin * 3 + x_bin 
        
        # Urgency (High >= 5, Low < 5)
        u_bin = 1 if task['Urgency'] >= 5 else 0
        
        return (grid_sector, u_bin)

    def select_action(self, state, valid_actions, travel_times):
        if not valid_actions:
            return None
            
        if state not in self.q_table:
            self.q_table[state] = {a: 0.0 for a in range(self.num_vehicles)}
            
        # 1. EXPLORATION (Used only during pre-training)
        if random.uniform(0, 1) < self.epsilon:
            return random.choice(valid_actions)
            
        # 2. EXPLOITATION (Used during final evaluation)
        best_a = None
        max_q = -float('inf')
        
        # Check if this state has actually been learned (are all Q values 0?)
        state_learned = any(val != 0.0 for val in self.q_table[state].values())
        
        if state_learned:
            for a in valid_actions:
                q_val = self.q_table[state].get(a, 0.0)
                if q_val > max_q:
                    max_q = q_val
                    best_a = a
            return best_a if best_a is not None else valid_actions[0]
        else:
            # HEURISTIC FALLBACK: If state is unlearned, act like Greedy to avoid catastrophic failure
            best_a = min(valid_actions, key=lambda a: travel_times[a])
            return best_a

    def update_q_value(self, state, action, reward, next_state, next_valid_actions):
        if state not in self.q_table:
            self.q_table[state] = {a: 0.0 for a in range(self.num_vehicles)}
        if next_state not in self.q_table:
            self.q_table[next_state] = {a: 0.0 for a in range(self.num_vehicles)}
            
        old_v = self.q_table[state].get(action, 0.0)
        next_max = max([self.q_table[next_state].get(a, 0.0) for a in next_valid_actions]) if next_valid_actions else 0
        
        new_v = old_v + self.alpha * (reward + self.gamma * next_max - old_v)
        self.q_table[state][action] = new_v

def qlearning_allocation(vehicles_df, tasks_df, q_agent, is_training=False):
    allocations = {}
    engagement_details = []
    
    tasks_df = tasks_df.sort_values('Urgency', ascending=False)
    tasks_list = [row for _, row in tasks_df.iterrows()]
    
    for i, task in enumerate(tasks_list):
        state = q_agent.get_state(task)
        
        valid_actions = []
        travel_data = {}
        travel_times_only = {}
        
        for idx, vehicle in vehicles_df.iterrows():
            if vehicle['Busy']: continue
            
            distance = np.sqrt((vehicle['Vehicle Position (x, y)'][0] - task['Task Position (x, y)'][0])**2 + 
                               (vehicle['Vehicle Position (x, y)'][1] - task['Task Position (x, y)'][1])**2)
            tt = distance / vehicle['Speed']
            eng_time = task['Duration (min)'] + tt
            
            if vehicle['Battery Level (%)'] >= eng_time:
                valid_actions.append(idx)
                travel_data[idx] = (tt, eng_time)
                travel_times_only[idx] = tt
                
        if not valid_actions:
            continue 
            
        action_idx = q_agent.select_action(state, valid_actions, travel_times_only)
        tt, eng_time = travel_data[action_idx]
        
        # --- OPTIMIZED REWARD SHAPING ---
        # Huge reward for fulfilling tasks, minus heavy penalty for wasted travel time
        reward = 100 - (tt * 3) + (task['Urgency'] * 5)
        
        next_state = q_agent.get_state(tasks_list[i+1]) if i+1 < len(tasks_list) else state
        
        # Update policy only if training
        if is_training:
            q_agent.update_q_value(state, action_idx, reward, next_state, valid_actions)
        
        # Apply Allocation
        v_id = vehicles_df.at[action_idx, 'Vehicle ID']
        allocations[task['Task ID']] = v_id
        
        vehicles_df.at[action_idx, 'Battery Level (%)'] -= eng_time
        vehicles_df.at[action_idx, 'Busy'] = True
        vehicles_df.at[action_idx, 'Remaining Duration'] = float(eng_time)
        
        engagement_details.append({
            "task_id": task['Task ID'], "task_duration": task['Duration (min)'],
            "travel_time": tt, "engagement_time": eng_time,
            "normalized_engagement_time": eng_time / task['Duration (min)'],
            "energy_consumed": eng_time
        })
        
    return allocations, engagement_details

def pre_train_agent(q_agent, initial_vehicles, num_episodes=2000):
    """ Offline pre-training sandbox to fill the Q-Table. """
    print(f"Pre-training Q-Learning agent for {num_episodes} episodes...")
    for episode in range(num_episodes):
        # Create a dummy environment for this episode
        v_df = copy.deepcopy(initial_vehicles)
        v_df['Busy'] = False
        v_df['Remaining Duration'] = 0.0  
        v_df["Battery Level (%)"] = 100.0 # Reset battery
        
        # Generate random batch of tasks
        dummy_tasks = []
        for i in range(10):
            dummy_tasks.append({
                'Task ID': f"TR{i}", 
                'Task Position (x, y)': (random.randint(0, 100), random.randint(0, 100)),
                'Urgency': random.randint(0, 9),
                'Duration (min)': random.randint(10, 30)
            })
        import pandas as pd
        t_df = pd.DataFrame(dummy_tasks)
        
        # Run allocation in training mode
        qlearning_allocation(v_df, t_df, q_agent, is_training=True)
        
        # Decay exploration rate over time
        if q_agent.epsilon > 0.01:
            q_agent.epsilon *= 0.995
            
    # Force epsilon to 0 for final evaluation
    q_agent.epsilon = 0.0
    print("Pre-training complete. Agent is now in pure exploitation mode.")
