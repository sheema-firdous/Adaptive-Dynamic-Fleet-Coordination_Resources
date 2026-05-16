# fleet_auction_allocationDynamic.py
import numpy as np

def calculate_distance(vehicle_pos, task_pos):
    return np.sqrt((vehicle_pos[0] - task_pos[0])**2 + (vehicle_pos[1] - task_pos[1])**2)

def auction_allocation(vehicles_df, tasks_df):
    """
    Advanced Energy-Aware Auction Allocation.
    Incorporates a non-linear battery penalty to balance fleet energy utilization.
    """
    allocations = {}
    engagement_details = []
    
    # Sort tasks by Urgency descending
    sorted_tasks = tasks_df.sort_values(by='Urgency', ascending=False)
    
    for _, task in sorted_tasks.iterrows():
        task_id = task['Task ID']
        task_pos = task['Task Position (x, y)']
        task_urgency = task['Urgency']
        task_duration = task['Duration (min)']
        
        best_bid = -float('inf')
        winning_vehicle_idx = None
        winning_travel_time = 0
        winning_engagement_time = 0
        
        for idx, vehicle in vehicles_df.iterrows():
            if vehicle['Busy']:
                continue
                
            distance = calculate_distance(vehicle['Vehicle Position (x, y)'], task_pos)
            travel_time = distance / vehicle['Speed'] if vehicle['Speed'] > 0 else float('inf')
            engagement_time = task_duration + travel_time
            current_battery = vehicle['Battery Level (%)']
            
            # Absolute constraint: Must have enough battery
            if current_battery < engagement_time:
                bid = -float('inf')
            else:
                # Calculate remaining battery percentage IF this task is taken
                # Assuming max battery is approx 100 for normalization
                remaining_battery_ratio = (current_battery - engagement_time) / 100.0
                
                # --- ADVANCED BIDDING FUNCTION ---
                # 1. Reward Urgency
                # 2. Penalize Travel Time (Distance)
                # 3. Dynamic Battery Penalty: Avoid draining vehicles below 20%
                w_urgency = 20
                w_time = 2
                
                # Exponential penalty: spikes significantly as remaining battery approaches 0
                battery_penalty = 10 * np.exp(-5 * remaining_battery_ratio) 
                
                bid = (task_urgency * w_urgency) - (travel_time * w_time) - battery_penalty
            
            if bid > best_bid:
                best_bid = bid
                winning_vehicle_idx = idx
                winning_travel_time = travel_time
                winning_engagement_time = engagement_time
                
        # Assign task to the winner
        if winning_vehicle_idx is not None:
            v_id = vehicles_df.at[winning_vehicle_idx, 'Vehicle ID']
            allocations[task_id] = v_id
            
            # Update vehicle states exactly as the baseline does
            vehicles_df.at[winning_vehicle_idx, 'Battery Level (%)'] -= winning_engagement_time
            vehicles_df.at[winning_vehicle_idx, 'Busy'] = True
            vehicles_df.at[winning_vehicle_idx, 'Remaining Duration'] = float(winning_engagement_time)
            
            engagement_details.append({
                "task_id": task_id,
                "task_duration": task_duration,
                "travel_time": winning_travel_time,
                "engagement_time": winning_engagement_time,
                "normalized_engagement_time": winning_engagement_time / task_duration if task_duration > 0 else 0,
                "energy_consumed": winning_engagement_time
            })
            
    return allocations, engagement_details
