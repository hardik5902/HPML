OK_FORMAT = True

test = {   'name': 'c3',
    'points': 3,
    'suites': [   {   'cases': [   {   'code': '>>> (kv_cache_bytes(32, 8, 128, 8192, 1) == 2 ** 30, kv_cache_bytes(1, 1, 1, 1, 1) == 4)\n(True, True)',
                                       'failure_message': 'kv_cache_bytes is wrong on the examples.',
                                       'hidden': False,
                                       'locked': False,
                                       'points': 1},
                                   {   'code': '>>> (max_concurrent_requests(80000000000.0, 16000000000.0, 32, 8, 128, 8192) == 59, max_concurrent_requests(10000000000.0, 16000000000.0, 32, 8, 128, '
                                               '8192) == 0)\n'
                                               '(True, True)',
                                       'failure_message': 'max_concurrent_requests is wrong on the example, or when the weights do not fit.',
                                       'hidden': False,
                                       'locked': False,
                                       'points': 1}],
                      'scored': True,
                      'setup': '',
                      'teardown': '',
                      'type': 'doctest'}]}
