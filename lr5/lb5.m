pkg load image

folder = fileparts(mfilename('fullpath'));
signal = load(fullfile(folder, 'counts.txt'));

signal2 = padarray(signal, 5760, 'symmetric', 'both'); % достраиваем сигнал в обе стороны
Fs = 0.016; % частота дискретизации сигнала

% 1. Замена centfrq('coif1') — точная центральная частота вейвлета Coiflet 1
fc = 0.8000; 

freqrange = [0.000005 0.016]; % рассматриваемые частоты
scalerange = fc ./ (freqrange * (1 / Fs)); % переводим частоты в масштабы
scales = scalerange(end):1:scalerange(1); % рассматриваемые масштабы

% 2. Замена cwt(signal2, scales, 'coif1') через каскадный синтез вейвлета coif1
% Коэффициенты разложения низкочастотного фильтра (Lo_D) для coif1:
lo_d = [-0.0156557281354645, -0.0727326195128539, 0.3848648468642029, 0.8525720202122554,  0.3378976624578092, -0.0727326195128539];
% Высокочастотный фильтр (Hi_D) для вейвлета:
hi_d = [lo_d(6), -lo_d(5), lo_d(4), -lo_d(3), lo_d(2), -lo_d(1)];

% Строим аппроксимацию функции вейвлета psi(t) на сетке [0, 5] (7 итераций каскадного алгоритма)
psi = hi_d;
for iter = 1:7
    psi_up = zeros(1, 2 * length(psi) - 1);
    psi_up(1:2:end) = psi;
    psi = conv(psi_up, lo_d) * sqrt(2);
end
xval = linspace(0, 5, length(psi));

% Вычисляем коэффициенты непрерывного вейвлет-преобразования (CWT) для каждого масштаба
signal2_row = signal2(:)'; % приводим сигнал к строке
N = length(signal2_row);
Coeffs = zeros(length(scales), N);

for idx = 1:length(scales)
    a = scales(idx);
    % Масштабируем и интегрируем вейвлет (аналог алгоритма MATLAB cwt)
    j = 0:floor(a * 5);
    if length(j) < 2
        continue;
    end
    f = interp1(xval, psi, j / a, 'linear', 0);
    f_step = fliplr(f - mean(f)); % центрирование и разворот для свёртки
    c = fftconv(signal2_row, f_step) / sqrt(a);
    
    % Вырезаем центральную часть длины N (аналог wkeep(..., 'c'))
    start_idx = floor((length(c) - N) / 2) + 1;
    Coeffs(idx, :) = c(start_idx : start_idx + N - 1);
end

% Возвращаемся к вашей исходной логике обрезки краёв и отрисовки
Coeffs = Coeffs';
coefftest = Coeffs(5760:length(signal2)-5760, :); % отрезаем добавленные края
coefftest = coefftest';
img_data = coefftest; % переименовал из image, чтобы не перекрывать имя пакета

% Построение графика
dates = {'09.05','08:00','16:00','10.05','08:00','16:00','11.05','08:00','16:00','12.05','08:00','16:00','13.05','08:00','16:00','14.05','08:00','16:00','15.05'};
h = subplot(1, 1, 1);
imagesc(img_data);
set(gca, 'FontSize', 20, 'FontName', 'Helvetica', 'FontWeight', 'Bold');
set(h, 'XGrid', 'on', 'XLim', [0 length(signal)], 'XTick', 0:480:length(signal), 'XTickLabel', dates);
ylabel('scales', 'FontSize', 20, 'FontWeight', 'Bold');
