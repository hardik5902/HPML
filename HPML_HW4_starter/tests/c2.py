OK_FORMAT = True

test = {   'name': 'c2',
    'points': 2,
    'suites': [   {   'cases': [   {   'code': ">>> _rows = [('aten::addmm', 0.004), ('aten::linear', 0.0005), ('aten::_scaled_dot_product_flash_attention_for_cpu', 0.002), ('aten::layer_norm', "
                                               "0.001), ('aten::cat', 0.0005)]\n"
                                               '>>> _r = op_breakdown(_rows, 0.01)\n'
                                               ">>> (set(_r) == {'matmul', 'attention', 'other ops', 'unattributed wall'}, abs(_r['matmul'] - 0.0045) < 1e-12, abs(_r['attention'] - 0.002) < 1e-12, "
                                               "abs(_r['other ops'] - 0.0015) < 1e-12, abs(_r['unattributed wall'] - 0.002) < 1e-12)\n"
                                               '(True, True, True, True, True)',
                                       'failure_message': 'op_breakdown is wrong on a small profile.',
                                       'hidden': False,
                                       'locked': False,
                                       'points': 1}],
                      'scored': True,
                      'setup': '',
                      'teardown': '',
                      'type': 'doctest'}]}
