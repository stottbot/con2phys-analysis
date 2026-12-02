function fieldtrip_wpli_check_ft(indir, mice)
% FieldTrip check of the Q5 wPLI, step 2 of 3.
% Reads mouse_NN.mat written by fieldtrip_wpli_check_export.py (the exact cleaned region signals q05_lfp_wpli.py used and the 0-based start sample of
% each KEPT 2 s window) and recomputes wPLI with FieldTrip (release 20251218). One FieldTrip trial per kept window, so the windows are ours exactly.
% Three runs per mouse:
%   A  'hanning' : FieldTrip as is: cfg.taper='hanning' (MATLAB symmetric Hann, no zero end points), cfg.polyremoval=0 (demean = scipy detrend 'constant'),
%                  cfg.pad = 2 s (no padding, so the grid is 0.5 Hz like ours), cfg.foilim=[1 100]; methods 'wpli' and 'wpli_debiased'.
%   B  'perhann' : each trial demeaned and multiplied by the PERIODIC Hann scipy uses, then FieldTrip with cfg.taper='rectwin', cfg.polyremoval=-1
%                  (no further removal): FieldTrip's own FFT and wPLI code on our exact taper; method 'wpli' (and debiased).
% Output: ft_mouse_NN.mat in indir (freq, wpli_A, wpli_A_signed, wpli2deb_A, wpli_B, wpli2deb_B; rows = pairs 1-2, 1-3, 2-3). Doubles, no rounding.
% Run: fieldtrip_wpli_check_ft('D:/analysis/con2phys/working/fieldtrip_wpli_check/<stamp>', [18 11 3])
addpath('D:/code/Github_repositories/fieldtrip'); ft_defaults;
pairs = [1 2; 1 3; 2 3];
for mouse = mice
    S = load(fullfile(indir, sprintf('mouse_%02d.mat', mouse)));
    fs = double(S.fs); nper = double(S.nper); starts = double(S.starts0(:)') + 1;   % 1-based
    sig = double(S.sig);
    ntr = numel(starts); tt = (0:nper-1)/fs;
    perhann = 0.5*(1 - cos(2*pi*(0:nper-1)/nper));          % scipy.signal.get_window('hann', n) (periodic)
    dA = []; dA.label = {'r1'; 'r2'; 'r3'}; dA.fsample = fs; dA.trial = cell(1, ntr); dA.time = cell(1, ntr);
    dB = dA;
    for k = 1:ntr
        seg = sig(:, starts(k):starts(k)+nper-1);
        dA.trial{k} = seg; dA.time{k} = tt;
        segd = seg - mean(seg, 2);
        dB.trial{k} = segd .* perhann; dB.time{k} = tt;
    end
    out = struct('mouse', mouse, 'ntrials', ntr);
    for run = 'AB'
        cfg = []; cfg.method = 'mtmfft'; cfg.output = 'fourier'; cfg.foilim = [1 100]; cfg.keeptrials = 'yes'; cfg.pad = nper/fs; cfg.feedback = 'no';
        if run == 'A'
            cfg.taper = 'hanning'; cfg.polyremoval = 0; freq = ft_freqanalysis(cfg, dA);
        else
            cfg.taper = 'rectwin'; cfg.polyremoval = -1; freq = ft_freqanalysis(cfg, dB);
        end
        f = freq.freq(:)';
        assert(numel(f) == 199 && max(abs(f - (1:0.5:100))) < 1e-9, 'frequency grid is not 1:0.5:100');
        assert(size(freq.fourierspctrm, 1) == ntr, 'trial count changed inside FieldTrip');
        cfgc = []; cfgc.method = 'wpli'; cfgc.feedback = 'no'; W = ft_connectivityanalysis(cfgc, freq);
        cfgc.method = 'wpli_debiased'; Dd = ft_connectivityanalysis(cfgc, freq);
        assert(isequal(W.label(:)', {'r1','r2','r3'}) && strcmp(W.dimord, 'chan_chan_freq'), 'unexpected wplispctrm layout');
        ws = zeros(3, numel(f)); wd = zeros(3, numel(f));
        for p = 1:3
            ws(p, :) = reshape(W.wplispctrm(pairs(p,1), pairs(p,2), :), 1, []);
            wd(p, :) = reshape(Dd.wpli_debiasedspctrm(pairs(p,1), pairs(p,2), :), 1, []);
        end
        out.freq = f;
        out.(['wpli_' run '_signed']) = ws; out.(['wpli_' run]) = abs(ws); out.(['wpli2deb_' run]) = wd;
    end
    save(fullfile(indir, sprintf('ft_mouse_%02d.mat', mouse)), '-struct', 'out');
    fprintf('mouse %d: %d trials, saved ft_mouse_%02d.mat\n', mouse, ntr, mouse);
end
end
