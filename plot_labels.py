TARGET_LABELS = {
    'COHP': 'COHP',
    'Ef': r'$E_f$',
    'Eg': r'$E_g$',
    'k_lattice': r'$\kappa_{\mathrm{lattice}}$',
    'Eeq（V）': r'$E_{\mathrm{eq}}$ (V)',
    'Delta-Eh(meV)': r'$\Delta E_{\mathrm{hull}}$ (meV)',
    'Eads': r'Water $E_{\mathrm{ads}}$',
}

ALIASES = {
    'k_avg': 'k_lattice',
    'Eeq': 'Eeq（V）',
    'Delta-Eh': 'Delta-Eh(meV)',
}


def target_label(target):
    key = ALIASES.get(target, target)
    return TARGET_LABELS.get(key, target)
