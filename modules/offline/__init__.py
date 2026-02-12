from modules.offline.ntm import NTM
from modules.offline.ltp import LTP
from modules.offline.ntf import NTF
from modules.offline.ntc import NTC
from modules.offline.ncp import NCP
from modules.offline.costco import CoSTCo

def get_model(args):
    if args.model == 'LTP':
        model = LTP(args)
    elif args.model == 'NTF':
        model = NTF(args)
    elif args.model == 'NTC':
        model = NTC(args)
    elif args.model == 'NTM':
        model = NTM(args)
    elif args.model == 'NCP':
        model = NCP(args)
    elif args.model == 'CoSTCo':
        model = CoSTCo(args)
    else:
        raise NotImplementedError
    return model.to(args.device)
