import os
import shutil
import json
import time
import numpy as np
import torch
import open3d as o3d
from scipy.spatial.transform import Rotation as R
import matplotlib.pyplot as plt
from PIL import Image
from vggt_slam.slam_utils import decompose_camera, cosine_similarity

class GraphMap:
    def __init__(self):
        self.submaps = dict()
        self.rectifying_H_mats = []
        self.non_lc_submap_ids = []
    
    def get_num_submaps(self):
        return len(self.submaps)

    def add_submap(self, submap):
        submap_id = submap.get_id()
        self.submaps[submap_id] = submap
        if not submap.get_lc_status():
            self.non_lc_submap_ids.append(submap_id)
    
    def get_largest_key(self, ignore_loop_closure_submaps=False):
        """
        Get the largest key of the first node of any submap.
        Return: The largest key, or None if the dictionary is empty.
        """
        if len(self.submaps) == 0:
            return None
        if ignore_loop_closure_submaps:
            non_lc_keys = [key for key, submap in self.submaps.items() if not submap.get_lc_status()]
            return max(non_lc_keys)
        return max(self.submaps.keys())
    
    def get_submap(self, id):
        return self.submaps[id]

    def get_latest_submap(self, ignore_loop_closure_submaps=False):
        return self.get_submap(self.get_largest_key(ignore_loop_closure_submaps))

    def retrieve_best_semantic_frame(self, query_text_vector):
        overall_best_score = 0.0
        overall_best_submap_id = 0
        overall_best_frame_index = 0
        # search for best image to target image
        sorted_keys = sorted(self.submaps.keys())
        for index, submap_key in enumerate(sorted_keys):
            submap = self.submaps[submap_key]
            if submap.get_lc_status():
                continue
            submap_embeddings = submap.get_all_semantic_vectors()
            scores = []
            for index, embedding in enumerate(submap_embeddings):
                score = cosine_similarity(embedding, query_text_vector)
                scores.append(score)
            
            best_score_id = np.argmax(scores)
            best_score = scores[best_score_id]

            if best_score > overall_best_score:
                overall_best_score = best_score
                overall_best_submap_id = submap_key
                overall_best_frame_index = best_score_id

        return overall_best_score, overall_best_submap_id, overall_best_frame_index
    
    def retrieve_best_score_frame(self, query_vector, current_submap_id, ignore_last_submap=True):
        overall_best_score = 1000
        overall_best_submap_id = 0
        overall_best_frame_index = 0
        # search for best image to target image
        sorted_keys = sorted(self.submaps.keys())
        for index, submap_key in enumerate(sorted_keys):
            if submap_key == current_submap_id:
                continue

            if self.non_lc_submap_ids and ignore_last_submap and submap_key == self.non_lc_submap_ids[-1]:
                continue

            else:
                submap = self.submaps[submap_key]
                if submap.get_lc_status():
                    continue
                submap_embeddings = submap.get_all_retrieval_vectors()
                scores = []
                for index, embedding in enumerate(submap_embeddings):
                    score = torch.linalg.norm(embedding-query_vector)
                    # score = embedding @ query_vector.t()
                    scores.append(score.item())

                # for now assume we can only have at most one loop closure per submap
                
                best_score_id = np.argmin(scores)
                best_score = scores[best_score_id]

                if best_score < overall_best_score:
                    overall_best_score = best_score
                    overall_best_submap_id = submap_key
                    overall_best_frame_index = best_score_id

        return overall_best_score, overall_best_submap_id, overall_best_frame_index

    def get_frames_from_loops(self, loops):
        frames = []
        for detected_loop in loops:
            frames.append(self.submaps[detected_loop.detected_submap_id].get_frame_at_index(detected_loop.detected_submap_frame))
        return frames
    
    def get_submaps(self):
        return self.submaps.values()

    def ordered_submaps_by_key(self):
        for k in sorted(self.submaps):
            yield self.submaps[k]
    
    def get_all_homographies(self, graph):
        homographies = []
        for submap in self.ordered_submaps_by_key():
            for pose_num in range(len(submap.poses)):
                id = int(submap.get_id() + pose_num)
                homographies.append(graph.get_homography(id))
        return np.stack(homographies)

    def get_all_cam_matricies(self, graph, give_camera_mat):
        cam_mats = []
        for submap in self.ordered_submaps_by_key():
            if submap.get_lc_status():
                continue
            poses = submap.get_all_poses_world(graph, give_camera_mat=give_camera_mat)
            cam_mats.append(poses)
        return np.vstack(cam_mats)

    def write_poses_to_file(self, file_name, graph, give_camera_mat=False, kitti_format=False):
        all_poses = self.get_all_cam_matricies(give_camera_mat=True, graph=graph)
        with open(file_name, "w") as f:

            if self.rectifying_H_mats:
                assert len(self.rectifying_H_mats) == len(all_poses), "Number of rectifying mats and number of poses do not match"
                print("Using rectifying homographies when writing poses to file.")
            count = 0
            for submap_index, submap in enumerate(self.ordered_submaps_by_key()):
                if submap.get_lc_status():
                    continue
                frame_ids = submap.get_frame_ids()
                print(frame_ids)
                for frame_index, frame_id in enumerate(frame_ids):
                    pose = all_poses[count]
                    K, rotation_matrix, t, scale = decompose_camera(pose)
                    # print("Decomposed K:\n", K)
                    count += 1
                    x, y, z = t
                    if kitti_format:
                        pose_matrix = np.eye(4)
                        pose_matrix[:3, :3] = rotation_matrix
                        pose_matrix[:3, 3] = t
                        output = pose_matrix.flatten()[:-4]
                        output = np.array([float(frame_id), *output])
                    else:
                        quaternion = R.from_matrix(rotation_matrix).as_quat() # x, y, z, w
                        output = np.array([float(frame_id), x, y, z, *quaternion])
                    f.write(" ".join(f"{v:.8f}" for v in output) + "\n")    

    def write_points_to_file(self, graph, file_name):
        pcd_all = []
        colors_all = []
        for submap in self.ordered_submaps_by_key():
            pcd = submap.get_points_in_world_frame(graph)
            pcd = pcd.reshape(-1, 3)
            pcd_all.append(pcd)
            colors_all.append(submap.get_points_colors())
        pcd_all = np.concatenate(pcd_all, axis=0)
        colors_all = np.concatenate(colors_all, axis=0)
        if colors_all.max() > 1.0:
            colors_all = colors_all / 255.0
        pcd_all = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pcd_all))
        pcd_all.colors = o3d.utility.Vector3dVector(colors_all)
        o3d.io.write_point_cloud(file_name, pcd_all)

    def export_3dgs_submap_bundle(self, output_dir, graph, submap=None, max_points=50000):
        """
        Export one optimized submap as an atomic .npz bundle for an online 3DGS
        consumer. This is intentionally simpler than COLMAP export: the gsplat
        side can consume poses, intrinsics, image paths, and points directly.
        """
        os.makedirs(output_dir, exist_ok=True)
        if submap is None:
            submap = self.get_latest_submap(ignore_loop_closure_submaps=True)
        if submap.get_lc_status():
            return None

        processed_hw = submap.frames.shape[-2:]
        image_paths = []
        image_names = []
        Ks = []
        camtoworlds = []
        widths = []
        heights = []

        homography_list = [
            graph.get_homography(i + submap.get_id()) for i in range(len(submap.poses))
        ]
        for frame_index in range(len(submap.poses)):
            source_image_path = submap.img_names[frame_index] if frame_index < len(submap.img_names) else ""
            if not source_image_path:
                continue

            projection_mat = submap.proj_mats[frame_index] @ np.linalg.inv(homography_list[frame_index])
            projection_mat = projection_mat / projection_mat[-1, -1]
            K, rotation_matrix, t, _ = decompose_camera(projection_mat[0:3, :])
            K, width, height = self._intrinsics_to_original_image(K, source_image_path, processed_hw)

            pose_c2w = np.eye(4, dtype=np.float32)
            pose_c2w[:3, :3] = rotation_matrix.astype(np.float32)
            pose_c2w[:3, 3] = t.astype(np.float32)

            image_paths.append(os.path.abspath(source_image_path))
            image_names.append(os.path.basename(source_image_path))
            Ks.append(K.astype(np.float32))
            camtoworlds.append(pose_c2w)
            widths.append(width)
            heights.append(height)

        if len(image_paths) == 0:
            return None

        points = submap.get_points_in_world_frame(graph).reshape(-1, 3).astype(np.float32)
        colors = submap.get_points_colors().reshape(-1, 3)
        if colors.max() <= 1.0:
            colors = colors * 255.0
        colors = np.clip(colors, 0, 255).astype(np.uint8)

        if max_points is not None and max_points > 0 and len(points) > max_points:
            rng = np.random.default_rng(int(submap.get_id()))
            keep = rng.choice(len(points), size=max_points, replace=False)
            points = points[keep]
            colors = colors[keep]

        bundle_name = f"submap_{int(submap.get_id()):06d}.npz"
        final_path = os.path.join(output_dir, bundle_name)
        tmp_path = final_path + ".tmp"
        np.savez_compressed(
            tmp_path,
            submap_id=np.array(int(submap.get_id()), dtype=np.int64),
            T_world_submap=np.asarray(camtoworlds[0], dtype=np.float32),
            image_paths=np.array(image_paths, dtype=str),
            image_names=np.array(image_names, dtype=str),
            camtoworlds=np.stack(camtoworlds).astype(np.float32),
            Ks=np.stack(Ks).astype(np.float32),
            widths=np.array(widths, dtype=np.int32),
            heights=np.array(heights, dtype=np.int32),
            points=points,
            points_rgb=colors,
        )
        if os.path.exists(tmp_path + ".npz"):
            tmp_path = tmp_path + ".npz"
        os.replace(tmp_path, final_path)
        print(f"Exported online 3DGS submap bundle to {final_path}")
        return final_path

    def export_3dgs_graph_state(self, output_dir, graph):
        """
        Atomically export the current optimized non-loop submap placement for a
        streaming 3DGS consumer. Gaussian submaps can stay in local coordinates
        while this file updates their global transforms after graph optimization
        and loop closures.
        """
        os.makedirs(output_dir, exist_ok=True)
        submap_entries = []

        for submap in self.ordered_submaps_by_key():
            if submap.get_lc_status():
                continue

            processed_hw = submap.frames.shape[-2:]
            frames = []
            homography_list = [
                graph.get_homography(i + submap.get_id()) for i in range(len(submap.poses))
            ]
            for frame_index in range(len(submap.poses)):
                source_image_path = submap.img_names[frame_index] if frame_index < len(submap.img_names) else ""
                if not source_image_path:
                    continue

                projection_mat = submap.proj_mats[frame_index] @ np.linalg.inv(homography_list[frame_index])
                projection_mat = projection_mat / projection_mat[-1, -1]
                K, rotation_matrix, t, _ = decompose_camera(projection_mat[0:3, :])
                K, width, height = self._intrinsics_to_original_image(K, source_image_path, processed_hw)

                pose_c2w = np.eye(4, dtype=np.float32)
                pose_c2w[:3, :3] = rotation_matrix.astype(np.float32)
                pose_c2w[:3, 3] = t.astype(np.float32)

                frames.append(
                    {
                        "frame_index": int(frame_index),
                        "image_path": os.path.abspath(source_image_path),
                        "image_name": os.path.basename(source_image_path),
                        "T_world_camera": pose_c2w.tolist(),
                        "K": K.astype(float).tolist(),
                        "width": int(width),
                        "height": int(height),
                    }
                )

            if frames:
                submap_entries.append(
                    {
                        "submap_id": int(submap.get_id()),
                        "T_world_submap": frames[0]["T_world_camera"],
                        "num_frames": len(frames),
                        "frames": frames,
                    }
                )

        payload = {
            "version": int(time.time_ns()),
            "num_submaps": len(submap_entries),
            "num_loops": int(graph.get_num_loops()),
            "submaps": submap_entries,
        }

        final_path = os.path.join(output_dir, "graph_state.json")
        tmp_path = final_path + ".tmp"
        with open(tmp_path, "w") as f:
            json.dump(payload, f, indent=2)
        os.replace(tmp_path, final_path)
        print(f"Exported online 3DGS graph state to {final_path}")
        return final_path

    def _intrinsics_to_original_image(self, K, image_path, processed_hw):
        with Image.open(image_path) as img:
            original_width, original_height = img.size

        processed_height, processed_width = processed_hw
        target_size = 518
        resized_width = target_size
        resized_height = round(original_height * (resized_width / original_width) / 14) * 14

        crop_y = 0
        used_height = resized_height
        if resized_height > target_size:
            crop_y = (resized_height - target_size) // 2
            used_height = target_size

        pad_left = max((processed_width - resized_width) // 2, 0)
        pad_top = max((processed_height - used_height) // 2, 0)

        K_original = K.copy()
        scale_x = original_width / resized_width
        scale_y = original_height / resized_height
        K_original[0, 0] *= scale_x
        K_original[1, 1] *= scale_y
        K_original[0, 2] = (K[0, 2] - pad_left) * scale_x
        K_original[1, 2] = (K[1, 2] - pad_top + crop_y) * scale_y
        K_original[2] = np.array([0.0, 0.0, 1.0])

        return K_original, original_width, original_height

    def export_3dgs_inputs(self, output_dir, graph, max_points=100000):
        """
        Export a minimal COLMAP text reconstruction for 3D Gaussian Splatting.

        The output directory follows the layout expected by common 3DGS loaders:
        images/ plus sparse/0/{cameras.txt, images.txt, points3D.txt}.
        """
        os.makedirs(output_dir, exist_ok=True)
        images_dir = os.path.join(output_dir, "images")
        sparse_dir = os.path.join(output_dir, "sparse", "0")
        os.makedirs(images_dir, exist_ok=True)
        os.makedirs(sparse_dir, exist_ok=True)

        camera_lines = []
        image_lines = []
        seen_image_paths = set()

        image_id = 1
        for submap in self.ordered_submaps_by_key():
            if submap.get_lc_status():
                continue

            homography_list = [graph.get_homography(i + submap.get_id()) for i in range(len(submap.poses))]
            processed_hw = submap.frames.shape[-2:]

            for frame_index in range(len(submap.poses)):
                source_image_path = submap.img_names[frame_index] if frame_index < len(submap.img_names) else ""
                if not source_image_path:
                    continue

                source_image_abs = os.path.abspath(source_image_path)
                if source_image_abs in seen_image_paths:
                    continue
                seen_image_paths.add(source_image_abs)

                projection_mat = submap.proj_mats[frame_index] @ np.linalg.inv(homography_list[frame_index])
                projection_mat = projection_mat / projection_mat[-1, -1]
                K, rotation_matrix, t, _ = decompose_camera(projection_mat[0:3, :])
                K, width, height = self._intrinsics_to_original_image(K, source_image_path, processed_hw)

                pose_c2w = np.eye(4, dtype=np.float64)
                pose_c2w[:3, :3] = rotation_matrix
                pose_c2w[:3, 3] = t
                pose_w2c = np.linalg.inv(pose_c2w)
                qx, qy, qz, qw = R.from_matrix(pose_w2c[:3, :3]).as_quat()
                tx, ty, tz = pose_w2c[:3, 3]

                _, ext = os.path.splitext(source_image_path)
                if not ext:
                    ext = ".jpg"
                image_name = f"{image_id:06d}{ext.lower()}"
                target_image_path = os.path.join(images_dir, image_name)
                if not os.path.exists(target_image_path):
                    try:
                        os.symlink(source_image_abs, target_image_path)
                    except OSError:
                        shutil.copy2(source_image_abs, target_image_path)

                camera_lines.append(
                    f"{image_id} PINHOLE {width} {height} "
                    f"{K[0,0]:.8f} {K[1,1]:.8f} {K[0,2]:.8f} {K[1,2]:.8f}\n"
                )
                image_lines.append(
                    f"{image_id} {qw:.12f} {qx:.12f} {qy:.12f} {qz:.12f} "
                    f"{tx:.12f} {ty:.12f} {tz:.12f} {image_id} {image_name}\n"
                    "0.0 0.0 18446744073709551615\n"
                )
                image_id += 1

        pcd_all = []
        colors_all = []
        for submap in self.ordered_submaps_by_key():
            if submap.get_lc_status():
                continue
            pcd = submap.get_points_in_world_frame(graph).reshape(-1, 3)
            colors = submap.get_points_colors().reshape(-1, 3)
            if len(pcd) == 0:
                continue
            pcd_all.append(pcd)
            colors_all.append(colors)

        if len(pcd_all) == 0:
            raise ValueError("No 3D points available to export")

        pcd_all = np.concatenate(pcd_all, axis=0)
        colors_all = np.concatenate(colors_all, axis=0)
        if colors_all.max() <= 1.0:
            colors_all = colors_all * 255.0
        colors_all = np.clip(colors_all, 0, 255).astype(np.uint8)

        if max_points is not None and max_points > 0 and len(pcd_all) > max_points:
            rng = np.random.default_rng(0)
            keep = rng.choice(len(pcd_all), size=max_points, replace=False)
            pcd_all = pcd_all[keep]
            colors_all = colors_all[keep]

        with open(os.path.join(sparse_dir, "cameras.txt"), "w") as f:
            f.write("# Camera list with one line of data per camera:\n")
            f.write("# CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]\n")
            f.write(f"# Number of cameras: {len(camera_lines)}\n")
            f.writelines(camera_lines)

        with open(os.path.join(sparse_dir, "images.txt"), "w") as f:
            f.write("# Image list with two lines of data per image:\n")
            f.write("# IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME\n")
            f.write("# POINTS2D[] as (X, Y, POINT3D_ID)\n")
            f.write(f"# Number of images: {len(image_lines)}, mean observations per image: 0\n")
            f.writelines(image_lines)

        with open(os.path.join(sparse_dir, "points3D.txt"), "w") as f:
            f.write("# 3D point list with one line of data per point:\n")
            f.write("# POINT3D_ID, X, Y, Z, R, G, B, ERROR, TRACK[] as (IMAGE_ID, POINT2D_IDX)\n")
            f.write(f"# Number of points: {len(pcd_all)}, mean track length: 0\n")
            for point_id, (point, color) in enumerate(zip(pcd_all, colors_all), start=1):
                f.write(
                    f"{point_id} {point[0]:.8f} {point[1]:.8f} {point[2]:.8f} "
                    f"{int(color[0])} {int(color[1])} {int(color[2])} 1.000000\n"
                )

        print(f"Exported COLMAP text dataset for 3DGS to {output_dir}")
