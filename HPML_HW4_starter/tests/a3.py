OK_FORMAT = True

test = {   'name': 'a3',
    'points': 5,
    'suites': [   {   'cases': [   {   'code': '>>> _p = pack_int4(torch.tensor([1, -1], dtype=torch.int8))\n>>> (_p.dtype == torch.uint8, _p.tolist() == [241])\n(True, True)',
                                       'failure_message': 'pack_int4 is wrong on the example [1, -1].',
                                       'hidden': False,
                                       'locked': False,
                                       'points': 1},
                                   {   'code': '>>> _all = torch.arange(-8, 8, dtype=torch.int8)\n>>> (pack_int4(_all).numel() == 8, torch.equal(unpack_int4(pack_int4(_all)), _all))\n(True, True)',
                                       'failure_message': 'unpack_int4(pack_int4(q)) must return q for every code from -8 to 7.',
                                       'hidden': False,
                                       'locked': False,
                                       'points': 2}],
                      'scored': True,
                      'setup': '',
                      'teardown': '',
                      'type': 'doctest'}]}
