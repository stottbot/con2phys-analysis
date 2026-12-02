function fieldtrip_xcheck_q5q6(indir, outcsv, mice)
% FieldTrip cross-check for Q5/Q6, step 2 of 3.
% Reads mouse_NN.mat written by fieldtrip_xcheck_export.py (the exact per-area LFP signals and Granger-window indices the Python pass used) and recomputes with
% FieldTrip (release 20251218): coherence, imaginary coherence, wPLI, phase-slope index (from the FieldTrip coherency, summed the same way the Python does, plus
% FieldTrip's own 'psi' method as a sign/convention check) and bivariate-AR Granger causality (ft_mvaranalysis, bsmart, order 20).
% Definitions matched to q05_q06_connectivity.py: 2 s Hann windows, 50% overlap, constant detrend (polyremoval 0), frequencies 0:0.5:100, bands theta 4-10,
% beta 13-30, gamma 30-80, broad 1-100; Granger windows = the 150 random 2 s windows (z-scored per window, population std); GC(x->y) in nats.
% Time-domain GC (Python: ln var ratio) is compared with the FieldTrip spectral GC averaged over 0..Nyquist (Geweke: they integrate to the same number
% for the same model; with a finite order and finite data they agree approximately, not exactly).
% Output: one long CSV, columns mouse,measure,pair,band,value. Nothing is written to the raw data.
% Run: fieldtrip_xcheck_q5q6('D:/analysis/con2phys/working/fieldtrip_xcheck/<stamp>', '<out.csv>', [1 2 3])
addpath('D:/code/Github_repositories/fieldtrip'); ft_defaults;
if nargin < 3 || isempty(mice), mice = 1:18; end
bands = struct('name', {'theta_4_10', 'beta_13_30', 'gamma_30_80', 'broad_1_100'}, 'lo', {4, 13, 30, 1}, 'hi', {10, 30, 80, 100});
pairs = [1 2; 1 3; 2 3];
rows = {};   % mouse, measure, pair, band, value

% ---- orientation self-test: a known x->y coupled AR system must give GC(x->y) >> GC(y->x); this fixes how grangerspctrm(i,j) is read
rng(1);
nW = 60; n = 1000; X = randn(n, nW); Y = zeros(n, nW);
for t = 4:n, Y(t, :) = 0.4*Y(t-1, :) + 0.5*X(t-2, :) + 0.5*randn(1, nW); end
[g12, g21] = granger_pair(X', Y', 500, 5);
fprintf('self-test: GC(x->y) %.3f vs GC(y->x) %.4f (Python self-test uses the same system: 0.1+ vs <0.02)\n', g12, g21);
assert(g12 > 0.1 && g21 < 0.05, 'FieldTrip Granger orientation/self-test failed');

for mouse = mice
    S = load(fullfile(indir, sprintf('mouse_%02d.mat', mouse)));
    fs = double(S.fs); nper = double(S.nper); nover = nper/2; n_lfp = double(S.n_lfp);
    sig = [S.sig1(:)'; S.sig2(:)'; S.sig3(:)'];
    nseg = floor((n_lfp - nper)/nover) + 1;
    data = []; data.label = {'a1'; 'a2'; 'a3'}; data.fsample = fs; data.trial = cell(1, nseg); data.time = cell(1, nseg);
    tt = (0:nper-1)/fs;
    for k = 1:nseg
        s0 = (k-1)*nover;
        data.trial{k} = sig(:, s0+1:s0+nper); data.time{k} = tt;
    end
    cfg = []; cfg.method = 'mtmfft'; cfg.taper = 'hanning'; cfg.output = 'fourier'; cfg.foilim = [0 100]; cfg.keeptrials = 'yes';
    cfg.polyremoval = 0; cfg.pad = nper/fs; cfg.feedback = 'no';
    freq = ft_freqanalysis(cfg, data);
    f = freq.freq(:)';
    for p = 1:size(pairs, 1)
        i = pairs(p, 1); j = pairs(p, 2); pname = sprintf('%d-%d', i, j);
        cfgc = []; cfgc.channelcmb = {sprintf('a%d', i), sprintf('a%d', j)}; cfgc.feedback = 'no';
        cfgc.method = 'coh'; cfgc.complex = 'complex'; C = ft_connectivityanalysis(cfgc, freq);
        cc = reshape(C.cohspctrm, 1, []); assert(numel(cc) == numel(f), 'unexpected cohspctrm size'); coh = abs(cc).^2; icoh = abs(imag(cc));
        cfgc.method = 'wpli'; W = ft_connectivityanalysis(cfgc, freq); wp = abs(reshape(W.wplispctrm(i, j, :), 1, [])); assert(numel(wp) == numel(f) && isequal(W.label(:)', {'a1','a2','a3'}), 'unexpected wplispctrm layout');
        for b = 1:numel(bands)
            sel = f >= bands(b).lo & f <= bands(b).hi;
            rows(end+1, :) = {mouse, 'coh', pname, bands(b).name, nanmean_(coh(sel))};
            rows(end+1, :) = {mouse, 'icoh', pname, bands(b).name, nanmean_(icoh(sel))};
            rows(end+1, :) = {mouse, 'wpli', pname, bands(b).name, nanmean_(wp(sel))};
        end
        % phase-slope index, both orders, summed the way the Python psi() does (Im sum conj(C(f)) C(f+df) over the band); positive = first area leads
        for dirn = 1:2
            if dirn == 1, Cd = cc; dname = sprintf('%d>%d', i, j); else, Cd = conj(cc); dname = sprintf('%d>%d', j, i); end
            for b = 1:numel(bands)
                if strncmp(bands(b).name, 'broad', 5), continue; end
                sel = find(f >= bands(b).lo & f <= bands(b).hi);
                rows(end+1, :) = {mouse, 'psi', dname, bands(b).name, imag(sum(conj(Cd(sel(1:end-1))) .* Cd(sel(2:end))))};
            end
        end
        % FieldTrip's own psi method for the first pair order, one band, as a convention check (sign only is compared)
        cfgp = cfgc; cfgp.method = 'psi'; cfgp.bandwidth = (30 - 13)/2; cfgp.complex = 'complex';
        try
            P = ft_connectivityanalysis(cfgp, freq); ps = squeeze(P.psispctrm);
            [~, k0] = min(abs(P.freq - 21.5)); rows(end+1, :) = {mouse, 'ft_psi_at_21.5Hz_bw8.5', pname, 'beta_13_30', ps(k0)};
        catch ME
            fprintf('ft psi failed: %s\n', ME.message);
        end
        % Granger, both directions, windows from Python; z-score per window (population std) as in Python
        nwin = numel(S.widx0); XY = zeros(nwin, 2, nper);
        for w = 1:nwin
            a0 = S.widx0(w)*nper;
            for c = 1:2
                seg = sig(pairs(p, c), a0+1:a0+nper); XY(w, c, :) = (seg - mean(seg))/std(seg, 1);
            end
        end
        [gij, gji] = granger_pair(squeeze(XY(:, 1, :)), squeeze(XY(:, 2, :)), fs, 20);
        rows(end+1, :) = {mouse, 'gc_order20', sprintf('%d>%d', i, j), 'broad', gij};
        rows(end+1, :) = {mouse, 'gc_order20', sprintf('%d>%d', j, i), 'broad', gji};
    end
    fprintf('mouse %d done\n', mouse);
end
T = cell2table(rows, 'VariableNames', {'mouse', 'measure', 'pair', 'band', 'value'});
writetable(T, outcsv); fprintf('wrote %s (%d rows)\n', outcsv, height(T));
end

function m = nanmean_(x)
x = x(~isnan(x)); if isempty(x), m = NaN; else, m = mean(x); end
end

function [gxy, gyx] = granger_pair(x, y, fs, order)
% x, y: windows x samples. Bivariate AR(order) with FieldTrip (bsmart), spectral Granger averaged over 0..Nyquist = time-domain GC (Geweke).
nW = size(x, 1); n = size(x, 2);
d = []; d.label = {'x'; 'y'}; d.fsample = fs; d.trial = cell(1, nW); d.time = cell(1, nW);
for w = 1:nW, d.trial{w} = [x(w, :); y(w, :)]; d.time{w} = (0:n-1)/fs; end
cfg = []; cfg.method = 'bsmart'; cfg.order = order; cfg.demean = 'no'; cfg.feedback = 'no';
mdata = ft_mvaranalysis(cfg, d);
cfg = []; cfg.method = 'mvar'; cfg.foi = 0:0.5:fs/2; cfg.feedback = 'no';
mfreq = ft_freqanalysis(cfg, mdata);
cfg = []; cfg.method = 'granger'; cfg.feedback = 'no';
gr = ft_connectivityanalysis(cfg, mfreq);
G = gr.grangerspctrm;
fr = gr.freq(:)';
g12 = squeeze(G(1, 2, :))'; g21 = squeeze(G(2, 1, :))';
gxy = trapz(fr, g12)/(fr(end) - fr(1));
gyx = trapz(fr, g21)/(fr(end) - fr(1));
end
