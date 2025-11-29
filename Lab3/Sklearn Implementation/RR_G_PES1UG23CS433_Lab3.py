import numpy as np
from collections import Counter

def get_entropy_of_dataset(data: np.ndarray) -> float:
    """
    Calculate the entropy of the entire dataset using the target variable (last column).
    
    Args:
        data (np.ndarray): Dataset where the last column is the target variable
    
    Returns:
        float: Entropy value calculated using the formula: 
               Entropy = -Σ(p_i * log2(p_i)) where p_i is the probability of class i
    
    Example:
        data = np.array([[1, 0, 'yes'],
                        [1, 1, 'no'],
                        [0, 0, 'yes']])
        entropy = get_entropy_of_dataset(data)
        # Should return entropy based on target column ['yes', 'no', 'yes']
    """
    # Extract the target variable (last column)
    target_values = data[:, -1]
    
    # Get unique classes and their counts
    unique_classes, counts = np.unique(target_values, return_counts=True)
    
    # Calculate total number of samples
    total_samples = len(target_values)
    
    # Calculate entropy
    entropy = 0.0
    for count in counts:
        probability = count / total_samples
        if probability > 0:  # Handle case when probability is 0 to avoid log2(0)
            entropy -= probability * np.log2(probability)
    
    return entropy


def get_avg_info_of_attribute(data: np.ndarray, attribute: int) -> float:
    """
    Calculate the average information (weighted entropy) of a specific attribute.
    
    Args:
        data (np.ndarray): Dataset where the last column is the target variable
        attribute (int): Index of the attribute column to calculate average information for
    
    Returns:
        float: Average information calculated using the formula:
               Avg_Info = Σ((|S_v|/|S|) * Entropy(S_v)) 
               where S_v is subset of data with attribute value v
    
    Example:
        data = np.array([[1, 0, 'yes'],
                        [1, 1, 'no'],
                        [0, 0, 'yes']])
        avg_info = get_avg_info_of_attribute(data, 0)  # For attribute at index 0
        # Should return weighted average entropy for attribute splits
    """
    # Extract the attribute column
    attribute_values = data[:, attribute]
    
    # Get unique values in the attribute
    unique_values = np.unique(attribute_values)
    
    # Calculate total number of samples
    total_samples = len(data)
    
    # Calculate weighted average entropy
    avg_info = 0.0
    for value in unique_values:
        # Create subset of data with this attribute value
        subset_mask = attribute_values == value
        subset_data = data[subset_mask]
        
        # Calculate proportion of samples with this value
        proportion = len(subset_data) / total_samples
        
        # Calculate entropy of this subset
        subset_entropy = get_entropy_of_dataset(subset_data)
        
        # Add weighted entropy to average
        avg_info += proportion * subset_entropy
    
    return avg_info


def get_information_gain(data: np.ndarray, attribute: int) -> float:
    """
    Calculate the Information Gain for a specific attribute.
    
    Args:
        data (np.ndarray): Dataset where the last column is the target variable
        attribute (int): Index of the attribute column to calculate information gain for
    
    Returns:
        float: Information gain calculated using the formula:
               Information_Gain = Entropy(S) - Avg_Info(attribute)
               Rounded to 4 decimal places
    
    Example:
        data = np.array([[1, 0, 'yes'],
                        [1, 1, 'no'],
                        [0, 0, 'yes']])
        gain = get_information_gain(data, 0)  # For attribute at index 0
        # Should return the information gain for splitting on attribute 0
    """
    # Calculate dataset entropy
    dataset_entropy = get_entropy_of_dataset(data)
    
    # Calculate average information of the attribute
    avg_info = get_avg_info_of_attribute(data, attribute)
    
    # Calculate information gain
    information_gain = dataset_entropy - avg_info
    
    # Round to 4 decimal places
    return round(information_gain, 4)

def get_selected_attribute(data: np.ndarray) -> tuple:
    """
    Select the best attribute based on highest information gain.
    
    Args:
        data (np.ndarray): Dataset where the last column is the target variable
    
    Returns:
        tuple: A tuple containing:
            - dict: Dictionary mapping attribute indices to their information gains
            - int: Index of the attribute with the highest information gain
    
    Example:
        data = np.array([[1, 0, 2, 'yes'],
                        [1, 1, 1, 'no'],
                        [0, 0, 2, 'yes']])
        result = get_selected_attribute(data)
        # Should return something like: ({0: 0.123, 1: 0.456, 2: 0.789}, 2)
        # where 2 is the index of the attribute with highest gain
    """
    # Get number of attributes (excluding target variable)
    num_attributes = data.shape[1] - 1
    
    # Calculate information gain for all attributes
    gains_dict = {}
    for attr_index in range(num_attributes):
        gains_dict[attr_index] = get_information_gain(data, attr_index)
    
    # Find attribute with maximum information gain
    selected_attribute = max(gains_dict, key=gains_dict.get)
    
    return (gains_dict, selected_attribute)