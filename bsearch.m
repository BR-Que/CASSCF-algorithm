function idx = bsearch(arr, target)
% 二分查找：在升序数组 arr 中查找 target，返回其下标；未找到返回 0
lo = 1;
hi = numel(arr);
while lo <= hi
    mid = floor((lo + hi) / 2);
    if arr(mid) == target
        idx = mid;
        return;
    elseif arr(mid) < target
        lo = mid + 1;
    else
        hi = mid - 1;
    end
end
idx = 0;
end
