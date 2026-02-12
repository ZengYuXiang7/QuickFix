import copy


class EarlyStopMonitor:

    def __init__(self, patient, min_epoch):
        self.params = None
        self.patient = patient
        self.counter = 0
        self.val = 1e10
        self.min_epoch = min_epoch
        self.cur_epoch = 0
        self.epoch = -1

    def early_stop(self):
        return self.counter >= self.patient and self.cur_epoch >= self.min_epoch

    def track(self, epoch, params, val):
        self.cur_epoch = epoch
        if val < self.val:
            self.params = copy.deepcopy(params)
            self.epoch = epoch
            self.val = val
            self.counter = 0
        else:
            self.counter += 1
