OK_FORMAT = True

test = {   'name': 'a6',
    'points': 3,
    'suites': [   {   'cases': [   {   'code': '>>> _f, _b = matmul_cost(2, 3, 4)\n>>> (_f == 48, abs(_b - 104) < 1e-09)\n(True, True)',
                                       'failure_message': 'matmul_cost is wrong on the example.',
                                       'hidden': False,
                                       'locked': False,
                                       'points': 0.5},
                                   {   'code': '>>> (abs(roofline_time(1000000000.0, 1000000000.0, 1000000000000.0, 10000000000.0) - 0.1) < 1e-12, abs(roofline_time(1000000000000.0, 1000000.0, '
                                               '1000000000000.0, 10000000000.0) - 1.0) < 1e-12)\n'
                                               '(True, True)',
                                       'failure_message': 'roofline_time is wrong on a small case.',
                                       'hidden': False,
                                       'locked': False,
                                       'points': 0.5}],
                      'scored': True,
                      'setup': '',
                      'teardown': '',
                      'type': 'doctest'}]}
