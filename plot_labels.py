TARGET_LABELS = {
    'COHP': 'COHP',
    'Ef': r'$E_f$',
    'k_lattice': r'$\kappa_{\mathrm{lattice}}$',
    'Eads': r'Water $E_{\mathrm{ads}}$',
    'Eg': r'$E_g$',
    'Eeq': r'$E_{\mathrm{eq}}$ (V)',
    'delta-Eh': r'$\Delta E_{\mathrm{hull}}$ (meV)',
}

ALIASES = {
    'k_avg': 'k_lattice',
    'Eeq（V）': 'Eeq',
    'Delta-Eh(meV)': 'delta-Eh',
    'Delta-Eh': 'delta-Eh',
}


def target_label(target):
    key = ALIASES.get(target, target)
    return TARGET_LABELS.get(key, target)
