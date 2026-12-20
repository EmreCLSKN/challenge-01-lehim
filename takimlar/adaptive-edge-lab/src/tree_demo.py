from copy import deepcopy

def early_commands(commands):
    if [x['frame'] for x in commands] != [7,146]:
        raise ValueError('Unexpected original command schedule')
    first,second=deepcopy(commands)
    second.update(frame=120,reference_box=[406.5,90.,421.,125.])
    return [first,second]
