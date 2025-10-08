# TraversabilityScorer.py
import numpy as np

class traversability_score:
    # Calculates traversability scores based on velocity tracking error.
    def __init__(self, k=10.0, v_thr=0.1, filter_gain=0.9):

        self.k = k # steepness of the sigmoid
        self.v_thr = v_thr # midpoint threshold
        self.filter_gain = filter_gain # Kalman filter gain
        self.filtered_v_error = 0.0 # initial filtered error state
        
    # Calculate traversability score based on velocity tracking error (using a sigmoid function for smoothness)
    def calculate_traversability(self, ref_velocity, actual_velocity):
        # Extract only x and y components, we ignore z, because we focus on planar motion
        ref_xy = ref_velocity[:2]
        actual_xy = actual_velocity[:2]
        
        # Calculate mean squared velocity error
        v_error = 0.5 * np.sum((ref_xy - actual_xy) ** 2)
        
        # Apply 1-D Kalman filter
        self.filtered_v_error = (self.filter_gain * self.filtered_v_error + 
                               (1 - self.filter_gain) * v_error)
        
        # Apply sigmoid function
        traversability_score = 1.0 / (1.0 + np.exp(self.k * (self.filtered_v_error - self.v_thr)))
        
        return traversability_score, v_error, self.filtered_v_error
    
    # Reset the filtered error state
    def reset(self):
        self.filtered_v_error = 0.0