def validate(user_input):

    if not isinstance(user_input, dict):
        raise ValueError("User input must be a dictionary.")

    if len(user_input) == 0:
        raise ValueError("Empty input.")

    return True
