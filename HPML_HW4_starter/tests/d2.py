OK_FORMAT = True

test = {   'name': 'd2',
    'points': 5,
    'suites': [   {   'cases': [   {   'code': '>>> memory_aware_batching([(0, 3, 2), (0, 2, 2), (0, 1, 1)], max_batch=2, num_blocks=3) == [3, 5, 4]\nTrue',
                                       'failure_message': 'Check the worked example: the first blocked request prevents a later one from starting.',
                                       'hidden': False,
                                       'locked': False,
                                       'points': 1},
                                   {   'code': '>>> (memory_aware_batching([(5, 1, 3), (0, 2, 1), (0, 1, 1)], 1, 3) == [6, 2, 3], memory_aware_batching([], 4, 3) == [])\n(True, True)',
                                       'failure_message': 'Check the batch cap, idle periods, and empty input.',
                                       'hidden': False,
                                       'locked': False,
                                       'points': 1}],
                      'scored': True,
                      'setup': '',
                      'teardown': '',
                      'type': 'doctest'}]}
