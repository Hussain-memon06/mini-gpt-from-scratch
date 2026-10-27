import torch


def create_next_token_examples(token_ids, context_length):
    input_windows = []
    target_windows = []

    number_of_windows = len(token_ids) - context_length

    for start in range(number_of_windows):
        input_window = token_ids[start : start + context_length]
        target_window = token_ids[start + 1 : start + context_length + 1]

        input_windows.append(input_window)
        target_windows.append(target_window)

    inputs = torch.stack(input_windows)
    targets = torch.stack(target_windows)

    return inputs, targets