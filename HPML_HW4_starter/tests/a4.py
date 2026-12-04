OK_FORMAT = True

test = {   'name': 'a4',
    'points': 8,
    'suites': [   {   'cases': [   {   'code': '>>> weight_bytes(nn.Sequential(nn.Linear(8, 4, bias=False), nn.LayerNorm(4)), bits=4, group_size=4) == 48\nTrue',
                                       'failure_message': 'weight_bytes is wrong on the example.',
                                       'hidden': False,
                                       'locked': False,
                                       'points': 2},
                                   {   'code': '>>> weight_bytes(nn.Sequential(nn.Linear(8, 4, bias=False), nn.LayerNorm(4)), bits=8) == 32 + 4 * 2 + 8 * 2\nTrue',
                                       'failure_message': 'weight_bytes is wrong with group_size=None (one scale per row).',
                                       'hidden': False,
                                       'locked': False,
                                       'points': 2},
                                   {   'code': '>>> _qm = copy.deepcopy(model)\n'
                                               '>>> _ret = quantize_model_(_qm, bits=4, group_size=16)\n'
                                               '>>> (_ret is _qm, all((len(_row.unique()) <= 15 for _row in _qm.blocks[0].fc1.weight.reshape(-1, 16))))\n'
                                               '(True, True)',
                                       'failure_message': 'quantize_model_ does not return the same, quantized model.',
                                       'hidden': False,
                                       'locked': False,
                                       'points': 1}],
                      'scored': True,
                      'setup': '',
                      'teardown': '',
                      'type': 'doctest'}]}
