%function res = nmi_s(X, Y)
%res = p_entropy(X) + p_entropy(Y) - p_entropy([X, Y]);
%end

function res = nmi_s(X, Y)
HX = p_entropy(X);
HY = p_entropy(Y);
HXY = p_entropy([X, Y]);

MI = HX + HY - HXY;

res = 2 * MI / (HX + HY + eps);
end